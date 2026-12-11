import ast
import os
import time

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from train_val import build_dataset_from_folder
from gnn_model import NodeMLP_GCN
from data_utils import decode_chain
from analysis_utils import run_complete_analysis

MODEL_FILE = "best_model_cv.pth"
PARAMETER_FILE = "best_hyperparameters.txt"
BATCH_SIZE = 16
OUTPUT_DIR = "reviewer_analysis"
PROTEOME_SIZES = [1000, 5000, 10000, 50000, 100000]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nProtFlap TEST | device: {device}")
if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")


def load_best_hyperparameters():
    """Read 'key: value' lines of best_hyperparameters.txt."""
    params = {}
    for line in open(PARAMETER_FILE):
        if ":" not in line:
            continue
        key, value = (t.strip() for t in line.split(":", 1))
        if value.lower() in ("true", "false"):
            value = value.lower() == "true"
        else:
            try:
                value = ast.literal_eval(value)
                if isinstance(value, float) and value.is_integer():
                    value = int(value)
            except (ValueError, SyntaxError):
                pass
        params[key] = value
    return params


def load_model(dataset, p):
    model = NodeMLP_GCN(
        dataset[0].x.size(1),
        hidden_dim=p["hidden_dim"], num_gcn_layers=p["num_gcn_layers"],
        dropout=p["dropout"], use_residual=p["residual"],
        use_batch_norm=p["batch_norm"], activation=p["activation"],
        use_bias=p["use_bias"],
    ).to(device)
    state = torch.load(MODEL_FILE, map_location=device)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    return model.eval()


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()


def node_attr(batch, names, default):
    """First available per-node attribute as a numpy array, else default."""
    for n in names:
        if hasattr(batch, n):
            return getattr(batch, n).cpu().numpy().reshape(-1)
    return default


def run_inference(model, dataset):
    cols = {k: [] for k in ("y", "pred", "pdb", "res_idx", "chain", "res_no", "iface")}
    sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False):
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index)
            pred = (out[0] if isinstance(out, tuple) else out).cpu().numpy().reshape(-1)
            n = np.diff(batch.ptr.cpu().numpy())          # nodes per graph
            total = int(n.sum())
            idx = node_attr(batch, ["residue_indices"], np.concatenate([np.arange(k) for k in n]))
            chain = node_attr(batch, ["chain_codes"], np.zeros(total, dtype=int))
            cols["y"] += batch.y.cpu().numpy().reshape(-1).tolist()
            cols["pred"] += pred.tolist()
            cols["pdb"] += np.repeat(list(batch.pdb_name), n).tolist()
            cols["res_idx"] += idx.tolist()
            cols["chain"] += [decode_chain(c) for c in chain]
            cols["res_no"] += node_attr(batch, ["residue_numbers"], idx + 1).tolist()
            cols["iface"] += node_attr(batch, ["interface", "is_interface", "binding_site"],
                                       np.full(total, np.nan)).tolist()
    sync()
    return {k: np.asarray(v) for k, v in cols.items()}, time.perf_counter() - t0


def main():
    params = load_best_hyperparameters()
    print("\nBEST MODEL PARAMETERS")
    for k, v in params.items():
        print(f"{k}: {v}")

    print("\nBUILDING DATASET")
    sync()
    t0 = time.perf_counter()
    dataset = build_dataset_from_folder(os.getcwd())
    sync()
    prep_time = time.perf_counter() - t0
    if not dataset:
        raise ValueError("Dataset is empty.")
    n = len(dataset)
    print(f"Proteins: {n} | preprocessing {prep_time:.4f} s ({prep_time / n:.6f} s/protein)")

    model = load_model(dataset, params)

    print("\nRUNNING INFERENCE")
    c, inf_time = run_inference(model, dataset)
    print(f"Inference {inf_time:.4f} s ({inf_time / n:.6f} s/protein)")

    ok = np.isfinite(c["y"].astype(float)) & np.isfinite(c["pred"].astype(float))
    run_complete_analysis(
        y_true=c["y"][ok].astype(float), y_pred=c["pred"][ok].astype(float),
        pdb_names=c["pdb"][ok], residue_indices=c["res_idx"][ok],
        interfaces=c["iface"][ok].astype(float),
        chains=c["chain"][ok], residue_numbers=c["res_no"][ok],
        preprocessing_time=prep_time, inference_time=inf_time,
        output_dir=OUTPUT_DIR, proteome_sizes=PROTEOME_SIZES,
    )
    print(f"\nTEST COMPLETE\nResults: {os.path.abspath(OUTPUT_DIR)}\n")


if __name__ == "__main__":
    main()
