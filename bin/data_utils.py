import logging
import re

import numpy as np
import pandas as pd

# Tinker analyze columns, in the order written by pytinker
ENERGY_TERMS = (
    "EB", "EA", "EBA", "EUB", "EAA", "EOPB", "EOPD", "EID", "EIT", "ET",
    "EPT", "EBT", "EAT", "ETT", "EV", "ER", "EDSP", "EC", "ECD", "ED",
    "EM", "EP", "ECT", "ERXF", "ES", "ELF", "EG", "EX",
)


# ============================================================
# CHAIN / RESIDUE HELPERS
# ============================================================

def norm_chain(chain):
    """Chain id as a clean string. Blank / '-' / NaN (no chain) -> ''."""
    if chain is None:
        return ""
    c = str(chain).strip()
    return "" if c in ("", "-", "_", "nan", "NaN", "None") else c


def parse_residue_number(value):
    """'12', '12,' or '12A' -> 12. Returns None if there is no number."""
    m = re.search(r"-?\d+", str(value).replace(",", ""))
    return int(m.group()) if m else None


def encode_chain(chain):
    """Chain id -> integer (stored per node in the PyG Data object)."""
    c = norm_chain(chain)
    return int.from_bytes(c.encode()[:7], "big") if c else 0


def decode_chain(code):
    code = int(code)
    if code == 0:
        return ""
    return code.to_bytes((code.bit_length() + 7) // 8, "big").decode()


# ============================================================
# RMSF CSV (columns: Chain, Residue, EB ... EX, rmsf_norm)
# ============================================================

def _read_table(csv_file):
    df = pd.read_csv(csv_file)
    has_chain = "Chain" in df.columns
    df["Chain"] = df["Chain"].apply(norm_chain) if has_chain else ""
    if "Residue" in df.columns:
        df["Residue"] = df["Residue"].apply(parse_residue_number)
        df = df.dropna(subset=["Residue"]).copy()
        df["Residue"] = df["Residue"].astype(int)
    return df, has_chain


def load_rmsf_data(pdb_name):
    """rmsf_norm values in CSV row order (kept for older code)."""
    csv_file = f"{pdb_name}.csv"
    try:
        df = pd.read_csv(csv_file)
        if "rmsf_norm" not in df.columns:
            logging.error(f"'rmsf_norm' column not found in {csv_file}")
            return None
        return df["rmsf_norm"].values
    except FileNotFoundError:
        logging.error(f"CSV file {csv_file} not found.")
        return None


def load_rmsf_dict(pdb_name):
    """{(chain, residue_number): rmsf_norm}. If the CSV has no Chain
    column (old files) the chain part of the key is ''."""
    csv_file = f"{pdb_name}.csv"
    try:
        df, _ = _read_table(csv_file)
    except FileNotFoundError:
        logging.error(f"CSV file {csv_file} not found.")
        return None
    if "rmsf_norm" not in df.columns or "Residue" not in df.columns:
        logging.error(f"'rmsf_norm' or 'Residue' column not found in {csv_file}")
        return None
    out = {}
    for ch, res, val in zip(df["Chain"], df["Residue"], df["rmsf_norm"]):
        if (ch, res) in out:
            logging.warning(f"{csv_file}: duplicate residue {ch}{res}")
        out[(ch, res)] = float(val)
    return out


def align_rmsf_to_nodes(csv_file, node_keys):
    """rmsf_norm in graph-node order, matched by (chain, residue number),
    so the CSV rows may be in any order. node_keys = [(chain, resnum), ...].
    Returns (array or None, message)."""
    df, has_chain = _read_table(csv_file)
    if "rmsf_norm" not in df.columns:
        return None, "rmsf_norm missing"
    if not has_chain:                      # old CSV: row order must equal node order
        if len(df) != len(node_keys):
            return None, f"graph={len(node_keys)}, RMSF={len(df)} (no Chain column)"
        return df["rmsf_norm"].values.astype(np.float32), ""
    table = {(c, r): v for c, r, v in zip(df["Chain"], df["Residue"], df["rmsf_norm"])}
    missing = [k for k in node_keys if k not in table]
    if missing:
        return None, (f"{len(missing)} of {len(node_keys)} residues have no CSV row "
                      f"(first: {missing[0][0]}{missing[0][1]})")
    if len(table) != len(node_keys):
        return None, f"graph={len(node_keys)}, RMSF={len(table)}"
    return np.array([table[k] for k in node_keys], dtype=np.float32), ""
