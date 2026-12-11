#!/usr/bin/env python3
import argparse
import ast
import glob
import os
import shutil
import time
import traceback

import numpy as np
import pandas as pd
import torch
from openmm.app import PDBFile
from pdbfixer import PDBFixer
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Batch, Data

from bin.data_utils import norm_chain
from bin.gnn_model import NodeMLP_GCN
from bin.train_val import N_FEATURES, load_and_present_pdb

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}", flush=True)

MODEL_PATH = "models/best_model_cv.pth"
PARAMETER_PATH = "models/best_hyperparameters.txt"
BINARY_THRESHOLD = 0.0
ADD_MISSING_RESIDUES = False      # inserting residues would change the numbering
ADD_MISSING_ATOMS = True
REQUIRED = ["hidden_dim", "num_gcn_layers", "dropout", "residual", "batch_norm", "activation", "use_bias"]


def load_hyperparameters(path):
    """Read 'key: value' (or 'key = value') lines."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Hyperparameter file not found: {path}")
    params = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        sep = ":" if ":" in line else "=" if "=" in line else None
        if sep is None:
            continue
        key, value = (t.strip() for t in line.split(sep, 1))
        value = value.strip("\"'")
        if value.lower() in ("true", "false"):
            value = value.lower() == "true"
        elif value.lower() in ("none", "null"):
            value = None
        else:
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                pass
        params[key] = value
    missing = [k for k in REQUIRED if k not in params]
    if missing:
        raise ValueError(f"Missing required hyperparameters in {path}: {missing}")
    return params


def fix_pdb_in_place(pdb_file, backup=True):
    """Add missing atoms with PDBFixer. The file is replaced only after a successful write;
    the original is kept once as NAME.pdb.orig."""
    tmp = os.path.join(os.path.dirname(pdb_file), f".pdbfixer_tmp_{os.path.basename(pdb_file)}")
    print(f"Fixing PDB: {os.path.basename(pdb_file)}", flush=True)
    try:
        fixer = PDBFixer(filename=pdb_file)
        fixer.findMissingResidues()
        if not ADD_MISSING_RESIDUES:
            fixer.missingResidues = {}
        fixer.findMissingAtoms()
        print(f"Missing atoms: {sum(len(a) for a in fixer.missingAtoms.values())}", flush=True)
        print(f"Missing terminal atoms: {sum(len(a) for a in fixer.missingTerminals.values())}", flush=True)
        if ADD_MISSING_ATOMS:
            fixer.addMissingAtoms()
        with open(tmp, "w") as handle:
            PDBFile.writeFile(fixer.topology, fixer.positions, handle, keepIds=True)
        if not os.path.isfile(tmp) or os.path.getsize(tmp) == 0:
            raise RuntimeError("PDBFixer produced an empty output file.")
        if backup and not os.path.exists(pdb_file + ".orig"):
            shutil.copy2(pdb_file, pdb_file + ".orig")
        os.replace(tmp, pdb_file)
    except Exception as error:
        raise RuntimeError(f"PDBFixer failed for {pdb_file}: {error}") from error
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def find_csv(pdb_file):
    """Energy CSV beside the PDB: NAME.csv or NAME_residues.csv."""
    base = os.path.splitext(pdb_file)[0]
    return next((c for c in (base + ".csv", base + "_residues.csv") if os.path.isfile(c)), None)


def read_residue_names(pdb_file):
    """{(chain, residue number): residue name} from the ATOM records of the first model."""
    names = {}
    for line in open(pdb_file):
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM"):
            names.setdefault((norm_chain(line[21]), int(line[22:26])), line[17:20].strip())
    return names


def build_graph(pdb_file):
    """(Data, labels) for one PDB; labels[i] = (chain, residue number, residue name) of node i."""
    name = os.path.splitext(os.path.basename(pdb_file))[0]
    csv_file = find_csv(pdb_file)
    if csv_file is None:
        raise FileNotFoundError(f"Energy CSV not found beside the PDB: {name}.csv or {name}_residues.csv")
    chains = load_and_present_pdb(pdb_file, csv_file)
    if not chains:
        return None, []

    names = read_residue_names(pdb_file)
    x, labels, src, dst, weight, offset = [], [], [], [], [], 0
    for feats, keys, i, j, dist in chains:
        x.append(StandardScaler().fit_transform(feats))              # scaled per chain, as in training
        labels += [(chain or "-", str(num), names.get((chain, num), "NA")) for chain, num in keys]
        src += [i + offset, j + offset]
        dst += [j + offset, i + offset]
        weight += [1 / (dist + 1e-6)] * 2
        offset += len(keys)

    edge_index = torch.tensor(np.vstack([np.concatenate(src), np.concatenate(dst)]), dtype=torch.long)
    edge_attr = torch.tensor(np.concatenate(weight), dtype=torch.float)
    if edge_index.size(1) == 0:                                      # no edges: self loops
        edge_index, edge_attr = torch.arange(offset).repeat(2, 1), torch.ones(offset)

    data = Data(x=torch.tensor(np.vstack(x), dtype=torch.float), edge_index=edge_index, edge_attr=edge_attr)
    data.pdb_name = name
    return data, labels


def predict_single_pdb(pdb_file, model, outdir=None, fix=True, backup=True):
    start = time.perf_counter()
    name = os.path.splitext(os.path.basename(pdb_file))[0]
    print(f"\nProcessing: {os.path.basename(pdb_file)}", flush=True)
    try:
        if fix:
            fix_pdb_in_place(pdb_file, backup)
        data, labels = build_graph(pdb_file)
        if data is None:
            raise ValueError("No graph could be built for this PDB (see the log above).")

        batch = Batch.from_data_list([data]).to(device)
        with torch.no_grad():
            preds, _ = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        y_pred = preds.cpu().numpy().ravel()
        if len(y_pred) != len(labels):
            raise ValueError(f"{len(y_pred)} predictions but {len(labels)} residue labels.")

        outdir = outdir or os.path.dirname(pdb_file)
        os.makedirs(outdir, exist_ok=True)
        out_csv = os.path.join(outdir, f"{name}_predictions.csv")
        pd.DataFrame({
            "PDB_Name": name,
            "Chain": [l[0] for l in labels],
            "Residue_Number": [l[1] for l in labels],
            "Residue_Name": [l[2] for l in labels],
            "Residue_Index": np.arange(1, len(y_pred) + 1),          # running index over all chains
            "Predicted_RMSF_Norm": y_pred,
            "Predicted_Binary": (y_pred >= BINARY_THRESHOLD).astype(int),
        }).to_csv(out_csv, index=False)
        print(f"Prediction saved: {out_csv}\nPredicted residues: {len(y_pred)} "
              f"in {len({l[0] for l in labels})} chain(s)", flush=True)
    finally:
        print(f"Finished: {name} | Time: {time.perf_counter() - start:.2f} seconds", flush=True)


def resolve_input(item):
    """PDB files for one -i argument: a file, directory, wildcard, or a partial name.
    '1cczA' -> 1cczA.pdb if it exists, otherwise '1cc' -> 1cczA.pdb, 1cczB.pdb ...
    (names that start with the text first, then names that contain it)."""
    item = os.path.abspath(os.path.expanduser(item))
    if os.path.isdir(item):
        return glob.glob(os.path.join(item, "*.pdb"))
    folder, stem = glob.escape(os.path.dirname(item)), os.path.basename(item)
    for pattern in (item, item + ".pdb", f"{folder}/{stem}*.pdb", f"{folder}/*{stem}*.pdb"):
        matches = [p for p in glob.glob(pattern) if os.path.isfile(p) and p.lower().endswith(".pdb")]
        if matches:
            return matches
    return []


def collect_pdb_files(items):
    """All PDB files for the -i arguments (sorted, no duplicates)."""
    found = []
    for item in items:
        matches = resolve_input(item)
        if not matches:
            print(f"Skipping: no PDB found for '{item}'", flush=True)
        elif not os.path.exists(item) and not glob.has_magic(item):
            print(f"'{item}' matched: {', '.join(sorted(os.path.basename(p) for p in matches))}", flush=True)
        found += matches
    return sorted({os.path.abspath(p) for p in found if not os.path.basename(p).startswith(".pdbfixer_tmp_")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", nargs="+", required=True,
                        help="PDB file(s), directory/ies, wildcard(s) such as *.pdb, or the start of a name "
                             "(e.g. 1cc -> 1cczA.pdb).")
    parser.add_argument("-o", "--output", default=None,
                        help="Output directory for prediction CSVs (default: beside each PDB).")
    parser.add_argument("--no-fix", action="store_true", help="Skip PDBFixer and use the PDB as it is.")
    parser.add_argument("--no-backup", action="store_true",
                        help="Do not keep NAME.pdb.orig when PDBFixer rewrites a PDB.")
    args = parser.parse_args()

    for path in (MODEL_PATH, PARAMETER_PATH):
        if not os.path.isfile(path):
            raise SystemExit(f"File not found: {path}")
    pdb_files = collect_pdb_files(args.input)
    if not pdb_files:
        raise SystemExit("No .pdb files found. Provide a PDB file, wildcard, or directory.")

    p = load_hyperparameters(PARAMETER_PATH)
    model = NodeMLP_GCN(
        in_node_feats=N_FEATURES, hidden_dim=p["hidden_dim"], num_gcn_layers=p["num_gcn_layers"],
        dropout=p["dropout"], use_residual=p["residual"], use_batch_norm=p["batch_norm"],
        activation=p["activation"], use_bias=p["use_bias"]).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    print(f"\nFound {len(pdb_files)} PDB file(s). PDBFixer: {not args.no_fix} | "
          f"add missing residues: {ADD_MISSING_RESIDUES} | add missing atoms: {ADD_MISSING_ATOMS}", flush=True)
    start, failed = time.perf_counter(), 0
    for k, pdb_file in enumerate(pdb_files, 1):
        print(f"\n{'=' * 65}\n[{k}/{len(pdb_files)}] {os.path.basename(pdb_file)}\n{'=' * 65}", flush=True)
        try:
            predict_single_pdb(pdb_file, model, args.output, not args.no_fix, not args.no_backup)
        except Exception as error:
            failed += 1
            print(f"\nFAILED: {os.path.basename(pdb_file)}\nError: {error}", flush=True)
            traceback.print_exc()

    print(f"\n========== SUMMARY ==========\nTotal PDB files: {len(pdb_files)}\n"
          f"Successful: {len(pdb_files) - failed}\nFailed: {failed}\n"
          f"Total time: {time.perf_counter() - start:.2f} seconds\n==============================")


if __name__ == "__main__":
    main()
