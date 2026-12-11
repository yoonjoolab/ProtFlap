import numpy as np
import pandas as pd
import torch

try:
    from .data_utils import decode_chain
except ImportError:                      # run as plain scripts, not as a package
    from data_utils import decode_chain


def get_predictions(model, loader, device="cpu", return_chains=False):
    """Run the model on a loader. Returns y_true, y_pred, pdb_names, residue_indices
    (+ chain_codes, residue_numbers when return_chains=True), one entry per residue."""
    model.eval()
    y_true, y_pred, pdbs, idx, codes, nums = [], [], [], [], [], []

    with torch.no_grad():
        for b in loader:
            b = b.to(device)
            preds, _ = model(b.x, b.edge_index, getattr(b, "edge_attr", None),
                             getattr(b, "batch", None))
            n = np.diff(b.ptr.cpu().numpy())                    # nodes per graph
            node_idx = getattr(b, "residue_indices", torch.arange(b.num_nodes)).cpu().numpy()

            y_true += b.y.cpu().numpy().ravel().tolist()
            y_pred += preds.cpu().numpy().ravel().tolist()
            pdbs += np.repeat(list(b.pdb_name), n).tolist()
            idx += node_idx.tolist()
            codes += (b.chain_codes.cpu().numpy() if hasattr(b, "chain_codes")
                      else np.zeros(b.num_nodes, dtype=int)).tolist()
            nums += (b.residue_numbers.cpu().numpy() if hasattr(b, "residue_numbers")
                     else node_idx).tolist()

    out = (np.array(y_true), np.array(y_pred), pdbs, idx)
    return out + (codes, nums) if return_chains else out


def compare_rmsf_and_predictions(pdb_names, residue_indices, y_true, y_pred,
                                 chain_codes=None, residue_numbers=None):
    """One row per residue: PDB_Name, Chain, Residue, Residue_Index,
    Target_RMSF_norm, Predicted_RMSF_norm."""
    if chain_codes is None:
        chain_codes = [0] * len(pdb_names)
    if residue_numbers is None:
        residue_numbers = residue_indices

    results = []
    for pdb_name, res_idx, true_val, pred_val, code, res_num in zip(
            pdb_names, residue_indices, y_true, y_pred, chain_codes, residue_numbers):
        results.append({
            "PDB_Name": pdb_name,
            "Chain": decode_chain(code),
            "Residue": int(res_num),
            "Residue_Index": int(res_idx),
            "Target_RMSF_norm": float(true_val),
            "Predicted_RMSF_norm": float(pred_val),
        })

    return (pd.DataFrame(results)
            .sort_values(["PDB_Name", "Residue_Index"])
            .reset_index(drop=True))
