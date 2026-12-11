"""ProtFlap: build residue graphs, tune and cross-validate the GNN, and analyse the results."""
import glob
import logging
import os
import re
import subprocess
import time
from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import seaborn as sns
import torch
from aaindex import aaindex1
from Bio import PDB
from Bio.PDB.DSSP import dssp_dict_from_pdb_file
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import random_split
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

try:
    from .data_utils import ENERGY_TERMS, align_rmsf_to_nodes, decode_chain, encode_chain, norm_chain, parse_residue_number
    from .gnn_model import NodeMLP_GCN
except ImportError:                      # run as plain scripts, not as a package
    from data_utils import ENERGY_TERMS, align_rmsf_to_nodes, decode_chain, encode_chain, norm_chain, parse_residue_number
    from gnn_model import NodeMLP_GCN

torch.manual_seed(42)
np.random.seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"ProtFlap | device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""))

ANALYSIS_DIR = "reviewer_analysis"      # created only when a training / analysis step writes into it


def analysis_path(name):
    """Path inside ANALYSIS_DIR for writing (creates the folder on first use)."""
    os.makedirs(ANALYSIS_DIR, exist_ok=True)
    return os.path.join(ANALYSIS_DIR, name)

TARGET, PRED = "Target_RMSF_norm", "Predicted_RMSF_norm"      # columns of fold_*_predictions.csv
METRICS = ["RMSE", "MAE", "R2", "Pearson", "Spearman"]
MAX_DISTANCE = 15.0                                           # CA-CA edge cutoff (A)

THREE_TO_ONE = dict(zip(
    "ALA ARG ASN ASP CYS GLU GLN GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split(),
    "ARNDCEQGHILKMFPSTWYV"))
AMINO_ACIDS = "GAVLMIWFYSTCPNQKRHDE"
POLARITY = {"nonpolar": "AFGILMPVW", "polar_uncharged": "CNQSTY",
            "polar_positive": "HKR", "polar_negative": "DE"}
N_FEATURES = len(AMINO_ACIDS) + len(POLARITY) + 4 + 3 + len(ENERGY_TERMS)     # 59 per residue
HYDROPHOBICITY, SIZE, CHARGE = (aaindex1[k]["values"] for k in ("KYTJ820101", "FASG760101", "KLEP840101"))


# ============================================================
# METRICS
# ============================================================

def _safe_corr(fn, y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    if len(y_true) < 2 or y_true.std() == 0 or y_pred.std() == 0:
        return np.nan
    return fn(y_true, y_pred)[0]


def safe_pearson(y_true, y_pred):
    return _safe_corr(pearsonr, y_true, y_pred)


def safe_spearman(y_true, y_pred):
    return _safe_corr(spearmanr, y_true, y_pred)


def regression_metrics(y_true, y_pred):
    """RMSE, MAE, R2, Pearson, Spearman over the finite pairs."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred = y_true[ok], y_pred[ok]
    return {"RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
            "MAE": mean_absolute_error(y_true, y_pred),
            "R2": r2_score(y_true, y_pred),
            "Pearson": safe_pearson(y_true, y_pred),
            "Spearman": safe_spearman(y_true, y_pred)}


def count_flexible_residues(dataset, threshold=0.0):
    flexible = sum(int((d.y > threshold).sum()) for d in dataset)
    return flexible, sum(d.num_nodes for d in dataset) - flexible


# ============================================================
# RESIDUE FEATURES
# ============================================================

def parse_freesasa_output(output):
    """{(chain, residue number): SASA} from `freesasa --foreach-residue`."""
    sasa = {}
    for line in output.splitlines():
        parts = line.split()
        if line.startswith("#") or len(parts) < 6:
            continue
        try:
            sasa[(norm_chain(parts[1]), int(re.sub(r"\D", "", parts[2])))] = float(parts[5].replace(":", ""))
        except ValueError:
            continue
    return sasa


def dssp_simplified_encode(ss):
    return [1, 0, 0] if ss in ("H", "G", "I") else [0, 1, 0] if ss in ("E", "B") else [0, 0, 1]


def get_residue_features(residue, sasa, energies, dssp_value):
    """20 one-hot + 4 polarity + hydrophobicity, size, charge, exposure + 3 DSSP + 28 energies."""
    aa = THREE_TO_ONE.get(residue.get_resname(), "X")
    return ([int(aa == a) for a in AMINO_ACIDS]
            + [int(aa in members) for members in POLARITY.values()]
            + [HYDROPHOBICITY.get(aa, 0), SIZE.get(aa, 0), CHARGE.get(aa, 0), int(sasa >= 15)]
            + dssp_simplified_encode(dssp_value)
            + list(energies))


# ============================================================
# PDB + ENERGY CSV -> per-chain graph data
# ============================================================

def read_energy_table(csv_file):
    """({(chain, residue): 28 energies}, has_chain_column, n_rows) from the energy CSV
    (columns Chain, Residue, EB ... EX, rmsf_norm)."""
    df = pd.read_csv(csv_file)
    has_chain = "Chain" in df
    df["Chain"] = df["Chain"].apply(norm_chain) if has_chain else ""
    df["Residue"] = df["Residue"].apply(parse_residue_number)
    df = df.dropna(subset=["Residue"])
    if all(t in df for t in ENERGY_TERMS):
        values = df[list(ENERGY_TERMS)]
    else:                                                   # no names: 28 columns after Residue
        first = df.columns.get_loc("Residue") + 1
        values = df.iloc[:, first:first + 28]
    keys = zip(df["Chain"], df["Residue"].astype(int))
    return dict(zip(keys, values.values.tolist())), has_chain, len(df)


def load_and_present_pdb(pdb_file, csv_file=None):
    """Per chain: (features, [(chain, residue)], edge_i, edge_j, edge_distance). None on any problem.
    csv_file: the energy CSV (default: NAME.csv beside the PDB)."""
    name = os.path.splitext(os.path.basename(pdb_file))[0]
    csv_file = csv_file or os.path.join(os.path.dirname(pdb_file), f"{name}.csv")
    if not os.path.exists(csv_file):
        logging.error(f"CSV not found for {name}")
        return None
    try:
        structure = PDB.PDBParser(QUIET=True).get_structure("structure", pdb_file)
        energies, has_chain, n_csv = read_energy_table(csv_file)
        out = subprocess.run(["freesasa", "--foreach-residue", "--no-log", pdb_file],
                             capture_output=True, text=True, check=True)
        sasa = parse_freesasa_output(out.stdout)
        dssp = dssp_dict_from_pdb_file(pdb_file)[0]

        chains, n_residues, missing = [], 0, 0
        for chain in structure[0]:
            residues = [r for r in chain if PDB.is_aa(r)]
            n_residues += len(residues)
            if not residues:
                continue
            cid, feats, keys = norm_chain(chain.get_id()), [], []
            for r in residues:
                num = r.get_id()[1]
                e_key = (cid if has_chain else "", num)
                missing += e_key not in energies
                feats.append(get_residue_features(r, sasa.get((cid, num), 0), energies.get(e_key, [0] * 28),
                                                  dssp.get((chain.get_id(), r.get_id()), "-")))
                keys.append((cid, num))
            ca = np.array([r["CA"].coord if "CA" in r else [np.nan] * 3 for r in residues])
            i, j = np.nonzero(np.triu(cdist(ca, ca) < MAX_DISTANCE, 1))
            chains.append((np.array(feats, dtype=float), keys, i, j, np.linalg.norm(ca[i] - ca[j], axis=1)))
    except Exception as e:
        logging.error(f"{name}: preprocessing failed: {e}")
        return None

    if not chains:
        logging.error(f"No valid residues in {name}")
        return None
    if n_residues != n_csv:
        logging.warning(f"Mismatch {name}: PDB={n_residues}, CSV={n_csv}")
        return None
    if missing:
        logging.warning(f"{name}: {missing} residues have no row in the energy CSV (matched by chain + residue)")
    return chains


# ============================================================
# BUILD DATASET
# ============================================================

def build_dataset_from_folder(folder):
    """One PyG graph per .pdb with its .csv. Edges: CA-CA < 15 A, weight 1/distance."""
    data_list, runtimes = [], []
    pdb_files = sorted(f for f in os.listdir(folder) if f.endswith(".pdb"))
    print(f"\nFound {len(pdb_files)} PDB files.")

    for k, filename in enumerate(pdb_files, 1):
        name = filename[:-4]
        t0 = time.perf_counter()
        chains = load_and_present_pdb(os.path.join(folder, filename))
        elapsed = time.perf_counter() - t0
        if chains is None:
            continue
        runtimes.append({"PDB_Name": name, "Preprocessing_seconds": elapsed})

        x, node_keys, src, dst, weight, offset = [], [], [], [], [], 0
        for feats, keys, i, j, dist in chains:
            x.append(StandardScaler().fit_transform(feats))          # scaled per chain
            node_keys += keys
            src += [i + offset, j + offset]
            dst += [j + offset, i + offset]
            weight += [1 / (dist + 1e-6)] * 2
            offset += len(keys)

        rmsf, message = align_rmsf_to_nodes(os.path.join(folder, f"{name}.csv"), node_keys)
        if rmsf is None:
            print(f"[{k}/{len(pdb_files)}] Skipping {name}: {message}")
            continue

        n = offset
        edge_index = torch.tensor(np.vstack([np.concatenate(src), np.concatenate(dst)]), dtype=torch.long)
        edge_attr = torch.tensor(np.concatenate(weight), dtype=torch.float)
        if edge_index.size(1) == 0:                                  # no edges: self loops
            edge_index = torch.arange(n).repeat(2, 1)
            edge_attr = torch.ones(n)

        data = Data(x=torch.tensor(np.vstack(x), dtype=torch.float), edge_index=edge_index,
                    edge_attr=edge_attr, y=torch.tensor(rmsf, dtype=torch.float))
        data.pdb_name = name
        data.residue_indices = torch.arange(n)                       # node index in the graph
        data.chain_codes = torch.tensor([encode_chain(c) for c, _ in node_keys])
        data.residue_numbers = torch.tensor([r for _, r in node_keys])   # residue number in the PDB
        data_list.append(data)
        print(f"[{k}/{len(pdb_files)}] Added {name}: {n} residues | {elapsed:.3f} s")

    runtime_df = pd.DataFrame(runtimes)
    runtime_file = analysis_path("preprocessing_runtime_per_structure.csv")
    runtime_df.to_csv(runtime_file, index=False)
    if len(runtime_df):
        t = runtime_df["Preprocessing_seconds"]
        print(f"\nPreprocessing: {len(t)} structures, mean {t.mean():.4f} s, median {t.median():.4f} s "
              f"-> {runtime_file}")
    return data_list


# ============================================================
# TRAINING
# ============================================================

def make_model(in_feats, p):
    return NodeMLP_GCN(in_feats, hidden_dim=p["hidden_dim"], num_gcn_layers=p["num_gcn_layers"],
                       dropout=p["dropout"], use_residual=p["residual"], use_batch_norm=p["batch_norm"],
                       activation=p["activation"], use_bias=p["use_bias"]).to(device)


def train_epoch(model, loader, optimizer, criterion):
    model.train()
    total = n = 0
    for b in loader:
        b = b.to(device)
        optimizer.zero_grad()
        loss = criterion(model(b.x, b.edge_index)[0], b.y)
        loss.backward()
        optimizer.step()
        total += loss.item() * b.num_nodes
        n += b.num_nodes
    return total / n


@torch.no_grad()
def evaluate(model, loader, criterion):
    """(mean loss, per-residue dict: pred, y, pdb, index, chain, number)."""
    model.eval()
    total = n = 0
    out = {k: [] for k in ("pred", "y", "pdb", "index", "chain", "number")}
    for b in loader:
        b = b.to(device)
        pred = model(b.x, b.edge_index)[0]
        total += criterion(pred, b.y).item() * b.num_nodes
        n += b.num_nodes
        out["pred"] += pred.cpu().numpy().ravel().tolist()
        out["y"] += b.y.cpu().numpy().ravel().tolist()
        out["pdb"] += np.repeat(list(b.pdb_name), np.diff(b.ptr.cpu().numpy())).tolist()
        out["index"] += b.residue_indices.tolist()
        out["chain"] += b.chain_codes.tolist()
        out["number"] += b.residue_numbers.tolist()
    return total / n, out


def train_and_evaluate(trial, data_list):
    """Optuna objective: best validation loss on a 90/10 split."""
    p = {"learning_rate": trial.suggest_categorical("learning_rate", [1e-2, 1e-3, 1e-4]),
         "dropout": trial.suggest_float("dropout", 0.001, 0.3),
         "weight_decay": trial.suggest_categorical("weight_decay", [1e-4, 1e-3, 1e-2]),
         "batch_norm": trial.suggest_categorical("batch_norm", [True, False]),
         "residual": trial.suggest_categorical("residual", [True, False]),
         "activation": trial.suggest_categorical("activation", ["ReLU", "ELU"]),
         "use_bias": trial.suggest_categorical("use_bias", [True, False]),
         "hidden_dim": trial.suggest_categorical("hidden_dim", [64, 128, 256]),
         "num_gcn_layers": trial.suggest_int("num_gcn_layers", 2, 6)}

    n_train = int(0.9 * len(data_list))
    train_ds, val_ds = random_split(data_list, [n_train, len(data_list) - n_train])
    train_loader, val_loader = DataLoader(train_ds, 16, shuffle=True), DataLoader(val_ds, 16)

    model = make_model(data_list[0].x.size(1), p)
    optimizer = torch.optim.Adam(model.parameters(), lr=p["learning_rate"], weight_decay=p["weight_decay"])
    criterion = torch.nn.SmoothL1Loss()

    best, wait = float("inf"), 0
    for _ in range(100):
        train_epoch(model, train_loader, optimizer, criterion)
        val_loss = evaluate(model, val_loader, criterion)[0]
        best, wait = (val_loss, 0) if val_loss < best else (best, wait + 1)
        if wait >= 20:
            break
    return best


def predictions_table(out):
    """Validation predictions, one row per residue (the fold_*_predictions.csv file)."""
    df = pd.DataFrame({"PDB_Name": out["pdb"],
                       "Chain": [decode_chain(c) for c in out["chain"]],
                       "Residue": out["number"],
                       "Residue_Index": out["index"],
                       TARGET: out["y"],
                       PRED: out["pred"]})
    return df.sort_values(["PDB_Name", "Residue_Index"]).reset_index(drop=True)


def train_one_fold(fold_id, train_idx, val_idx, dataset, params, epochs=100, batch_size=16, patience=20):
    print(f"\n{'=' * 46}\nFOLD {fold_id}\n{'=' * 46}")
    train_loader = DataLoader([dataset[i] for i in train_idx], batch_size, shuffle=True)
    val_loader = DataLoader([dataset[i] for i in val_idx], batch_size)

    model = make_model(dataset[0].x.size(1), params)
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"],
                                 weight_decay=params["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.7, patience=10)
    criterion = torch.nn.SmoothL1Loss()

    best_loss, wait, best_state, best = float("inf"), 0, None, None
    train_losses, val_losses = [], []
    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion)
        val_loss, out = evaluate(model, val_loader, criterion)
        m = regression_metrics(out["y"], out["pred"])
        scheduler.step(val_loss)
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(f"[Fold {fold_id}] Epoch {epoch:03d} | Train {train_loss:.4f} | Val {val_loss:.4f} | "
              + " | ".join(f"{k} {v:.4f}" for k, v in m.items()))

        if val_loss < best_loss:
            best_loss, wait, best_state, best = val_loss, 0, deepcopy(model.state_dict()), (out, m)
        else:
            wait += 1
            if wait >= patience:
                print(f"[Fold {fold_id}] Early stopping at epoch {epoch}")
                break

    out, metrics = best
    model.load_state_dict(best_state)
    model_path = f"best_model_fold{fold_id}.pth"
    torch.save(model.state_dict(), model_path)

    predictions_table(out).to_csv(f"fold_{fold_id}_predictions.csv", index=False)
    with open(f"fold_{fold_id}_metrics.txt", "w") as f:
        f.writelines(f"{k}: {v:.4f}\n" for k, v in metrics.items())

    plt.figure()
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("SmoothL1 Loss")
    plt.title(f"Loss Curve Fold {fold_id}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"loss_curve_fold{fold_id}.png", dpi=300)
    plt.close()

    plt.figure()
    plt.scatter(out["y"], out["pred"], alpha=0.5)
    plt.xlabel("Target RMSF_norm")
    plt.ylabel("Predicted RMSF_norm")
    plt.title(f"Fold {fold_id}")
    plt.tight_layout()
    plt.savefig(f"scatter_fold{fold_id}.png", dpi=300)
    plt.close()

    print(f"\n[Fold {fold_id}] Best metrics: " + ", ".join(f"{k} {v:.4f}" for k, v in metrics.items()))
    return best_loss, model_path, metrics


def run_cross_validation(dataset, params, n_splits=10):
    rows = []
    for fold_id, (tr, va) in enumerate(KFold(n_splits, shuffle=True, random_state=42).split(dataset), 1):
        print(f"\nFold {fold_id}: {len(tr)} train, {len(va)} validation")
        loss, path, m = train_one_fold(fold_id, tr, va, dataset, params)
        rows.append({"Fold": fold_id, "Best_Val_Loss": loss, "Model": path, **m})

    df = pd.DataFrame(rows)
    df.to_csv("cross_validation_summary.csv", index=False)
    print(f"\n{'=' * 46}\n{n_splits}-FOLD CROSS VALIDATION SUMMARY\n{'=' * 46}")
    print(df[["Fold"] + METRICS].to_string(index=False))
    print("\nMean:\n", df[METRICS].mean(), "\n\nSD:\n", df[METRICS].std(), sep="")

    best = df.loc[df["Best_Val_Loss"].idxmin(), "Model"]
    if os.path.exists("best_model_cv.pth"):
        os.remove("best_model_cv.pth")
    os.rename(best, "best_model_cv.pth")
    print(f"\nBest model: {best} -> best_model_cv.pth")
    return df


# ============================================================
# ANALYSIS OF THE CROSS-VALIDATION PREDICTIONS
# ============================================================

def analyze_graph_connectivity(dataset):
    isolated = [int((torch.bincount(d.edge_index[0], minlength=d.num_nodes) == 0).sum()) for d in dataset]
    incomplete = sum(d.edge_index.size(1) < d.num_nodes * (d.num_nodes - 1) for d in dataset)
    print(f"\n===== GRAPH ANALYSIS (Cutoff = {MAX_DISTANCE:.0f} A) =====")
    print(f"Total residues: {sum(d.num_nodes for d in dataset)}")
    print(f"Total isolated residues: {sum(isolated)}")
    print(f"PDBs with isolated residues: {sum(i > 0 for i in isolated)}")
    print(f"PDBs NOT complete graphs: {incomplete}")


def read_fold_predictions():
    """[(file, DataFrame)] of fold_*_predictions.csv, target/prediction columns renamed to TARGET/PRED."""
    targets = [TARGET, "Target_RMSF", "Target", "rmsf_norm", "RMSF", "Actual_RMSF"]
    preds = [PRED, "Predicted_RMSF", "Prediction", "Predicted"]
    out = []
    for file in sorted(glob.glob("fold_*_predictions.csv")):
        df = pd.read_csv(file)
        t, p = (next((c for c in cols if c in df), None) for cols in (targets, preds))
        if t is None or p is None:
            print(f"Skipping {file}: columns {df.columns.tolist()}")
            continue
        out.append((file, df.rename(columns={t: TARGET, p: PRED})))
    return out


def _save(df, name):
    path = analysis_path(name)
    df.to_csv(path, index=False)
    print(f"\nSaved:\n{path}")


def _header(title):
    print(f"\n\n{'=' * 46}\n{title}\n{'=' * 46}")


def calculate_fold_metrics_from_csv():
    _header("PER-FOLD DISTRIBUTIONAL ANALYSIS")
    rows = []
    for file, df in read_fold_predictions():
        m = re.search(r"fold_(\d+)_predictions\.csv", file)
        ok = np.isfinite(df[TARGET]) & np.isfinite(df[PRED])
        rows.append({"Fold": int(m.group(1)) if m else file, "N_residues": int(ok.sum()),
                     **regression_metrics(df[TARGET], df[PRED])})
    if not rows:
        print("No fold prediction CSVs found.")
        return None
    df = pd.DataFrame(rows)
    print(df.to_string(index=False), "\n\nMean:\n", df[METRICS].mean(), "\n\nSD:\n", df[METRICS].std(), sep="")
    _save(df, "per_fold_distribution_metrics.csv")
    return df


def calculate_per_class_metrics():
    """Flexible (rmsf_norm >= 0) vs non-flexible residues, pooled over all folds."""
    _header("PER-CLASS ERROR ANALYSIS")
    frames = [df for _, df in read_fold_predictions()]
    if not frames:
        print("No prediction data.")
        return None
    all_df = pd.concat(frames, ignore_index=True)
    rows = []
    for name, sub in (("Flexible", all_df[all_df[TARGET] >= 0]), ("Non-flexible", all_df[all_df[TARGET] < 0])):
        m = regression_metrics(sub[TARGET], sub[PRED])
        rows.append({"Class": name, "N": len(sub), **m})
        print(f"\n{name}\nN        = {len(sub)}\n" + "\n".join(f"{k:<9}= {v:.4f}" for k, v in m.items()))
    df = pd.DataFrame(rows)
    _save(df, "per_class_metrics.csv")
    return df


def calculate_per_protein_metrics():
    rows = []
    for file, df in read_fold_predictions():
        if "PDB_Name" not in df:
            print(f"PDB_Name missing: {file}")
            continue
        for pdb, g in df.groupby("PDB_Name"):
            g = g[np.isfinite(g[TARGET]) & np.isfinite(g[PRED])]
            if len(g) < 2:
                continue
            err = g[PRED].values - g[TARGET].values
            rows.append({"PDB_Name": pdb, "Fold": os.path.basename(file), "N_residues": len(g),
                         "Target_mean": g[TARGET].mean(), "Target_std": g[TARGET].std(ddof=0),
                         "Prediction_mean": g[PRED].mean(), "Prediction_std": g[PRED].std(ddof=0),
                         "Mean_Error": err.mean(), "Mean_Absolute_Error": np.abs(err).mean(),
                         "Max_Absolute_Error": np.abs(err).max(), **regression_metrics(g[TARGET], g[PRED])})
    df = pd.DataFrame(rows)
    _header("PER-PROTEIN DISTRIBUTIONAL ANALYSIS")
    print(f"Proteins analyzed: {len(df)}")
    if len(df):
        for label, s in (("Mean", df[METRICS].mean()), ("Median", df[METRICS].median()),
                         ("SD", df[METRICS].std()), ("25th percentile", df[METRICS].quantile(0.25)),
                         ("75th percentile", df[METRICS].quantile(0.75))):
            print(f"\n{label}:\n{s}")
    _save(df, "per_protein_metrics.csv")
    return df


def identify_failure_cases(top_n=20):
    df = pd.read_csv(os.path.join(ANALYSIS_DIR, "per_protein_metrics.csv"))
    worst = {"RMSE": df.sort_values("RMSE", ascending=False).head(top_n),
             "MAE": df.sort_values("MAE", ascending=False).head(top_n),
             "Pearson": df.sort_values("Pearson").head(top_n)}
    for key, name in (("RMSE", "top_RMSE"), ("MAE", "top_MAE"), ("Pearson", "lowest_Pearson")):
        worst[key].to_csv(analysis_path(f"failure_cases_{name}.csv"), index=False)

    _header("FAILURE CASE ANALYSIS")
    cols = ["PDB_Name", "N_residues"] + METRICS
    print("\nWorst RMSE:\n", worst["RMSE"][cols].to_string(index=False), sep="")
    print("\nWorst Pearson:\n", worst["Pearson"][cols].to_string(index=False), sep="")

    names = set(worst["RMSE"]["PDB_Name"].astype(str))
    rows = []
    for file, d in read_fold_predictions():
        if "PDB_Name" not in d:
            continue
        sel = d[d["PDB_Name"].astype(str).isin(names)].copy()
        sel["Error"] = sel[PRED] - sel[TARGET]
        sel["Absolute_Error"] = sel["Error"].abs()
        sel["Fold"] = file
        rows.append(sel)
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(
            analysis_path("failure_cases_residue_level.csv"), index=False)


def plot_error_distributions():
    path = os.path.join(ANALYSIS_DIR, "per_protein_metrics.csv")
    if not os.path.exists(path):
        return
    df = pd.read_csv(path)
    for col, label in (("RMSE", "Per-protein RMSE"), ("Pearson", "Per-protein Pearson correlation")):
        plt.figure(figsize=(7, 5))
        sns.histplot(df[col].dropna(), kde=True)
        plt.xlabel(label)
        plt.ylabel("Number of proteins")
        plt.tight_layout()
        plt.savefig(analysis_path(f"per_protein_{col}_distribution.png"), dpi=300)
        plt.close()


# ============================================================
# RUNTIME
# ============================================================

def benchmark_inference_runtime(dataset, params):
    """Time one forward pass per structure (after a warm-up pass)."""
    if not dataset:
        return None
    model = make_model(dataset[0].x.size(1), params).eval()
    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    rows = []
    with torch.no_grad():
        for d in dataset:
            b = Batch.from_data_list([d]).to(device)
            model(b.x, b.edge_index)
            sync()
            t0 = time.perf_counter()
            model(b.x, b.edge_index)
            sync()
            rows.append({"PDB_Name": d.pdb_name, "N_residues": d.num_nodes,
                         "Inference_seconds": time.perf_counter() - t0})
    df = pd.DataFrame(rows)
    mean = df["Inference_seconds"].mean()
    _header("GNN INFERENCE RUNTIME")
    print(f"Structures: {len(df)}\nMean inference: {mean:.6f} s\n"
          f"Median inference: {df['Inference_seconds'].median():.6f} s")
    if mean > 0:
        print(f"Structures/hour: {3600 / mean:.0f}")
    _save(df, "inference_runtime_per_structure.csv")
    return df


def estimate_proteome_scale_runtime():
    files = [os.path.join(ANALYSIS_DIR, f) for f in
             ("preprocessing_runtime_per_structure.csv", "inference_runtime_per_structure.csv")]
    if not all(os.path.exists(f) for f in files):
        print("Runtime files missing.")
        return
    prep = pd.read_csv(files[0])["Preprocessing_seconds"].mean()
    inf = pd.read_csv(files[1])["Inference_seconds"].mean()
    _header("PROTEOME-SCALE FEASIBILITY")
    print(f"Mean preprocessing: {prep:.4f} s/structure\nMean inference: {inf:.6f} s/structure\n"
          f"Total: {prep + inf:.4f} s/structure")
    rows = []
    for n in (1000, 5000, 10000, 20000, 50000, 100000):
        h = [prep * n / 3600, inf * n / 3600, (prep + inf) * n / 3600]
        rows.append({"N_structures": n, "Preprocessing_hours": h[0], "Inference_hours": h[1],
                     "Total_hours": h[2], "Total_days": h[2] / 24})
        print(f"{n:,} proteins:\n  preprocessing = {h[0]:.2f} h\n  inference     = {h[1]:.2f} h\n"
              f"  total         = {h[2]:.2f} h ({h[2] / 24:.2f} days)")
    _save(pd.DataFrame(rows), "proteome_scale_runtime.csv")


# ============================================================
# MAIN
# ============================================================

def main():
    folder = os.getcwd()
    print(f"\nWorking directory:\n{folder}")

    dataset = build_dataset_from_folder(folder)
    print(f"\nBuilt {len(dataset)} protein graphs.")
    analyze_graph_connectivity(dataset)

    flexible, non_flexible = count_flexible_residues(dataset)
    print(f"\nTotal flexible residues: {flexible}\nTotal non-flexible residues: {non_flexible}")

    _header("HYPERPARAMETER OPTIMIZATION")
    study = optuna.create_study(direction="minimize")
    study.optimize(lambda trial: train_and_evaluate(trial, dataset), n_trials=25)
    trial = study.best_trial
    print("\nBest hyperparameters:")
    for k, v in trial.params.items():
        print(f"  {k}: {v}")
    with open("best_hyperparameters.txt", "w") as f:
        f.write("Best trial hyperparameters:\n")
        f.writelines(f"{k}: {v}\n" for k, v in trial.params.items())
        f.write(f"\nBest trial value: {trial.value:.6f}\n")

    run_cross_validation(dataset, trial.params, n_splits=10)

    print("\n\n" + "#" * 56 + "\n# REVIEWER 2 ANALYSIS\n" + "#" * 56)
    calculate_fold_metrics_from_csv()
    calculate_per_class_metrics()
    calculate_per_protein_metrics()
    identify_failure_cases(top_n=20)
    plot_error_distributions()
    benchmark_inference_runtime(dataset, trial.params)
    estimate_proteome_scale_runtime()

    print("\n" + "#" * 56 + "\n# ANALYSIS COMPLETE\n" + "#" * 56)
    print(f"\nReviewer analysis files are in:\n{os.path.abspath(ANALYSIS_DIR)}\n\nGenerated files include:")
    for name in sorted(os.listdir(ANALYSIS_DIR)):
        print(f"  {name}")


if __name__ == "__main__":
    main()
