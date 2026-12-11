# ProtFlap

# Prediction of Protein Flexibility

## System Requirements

- **Operating System:** Ubuntu 20.04 recommended.
- **Python:** 3.10+
- **CUDA Toolkit:** 12.2 (optional, for GPU acceleration).
- **NVIDIA GPU:** Required for GPU acceleration.

## Installation

### 1. Install Python Dependencies

All required Python packages are listed in `requirements.txt`.

```bash
./basic_install.sh requirements.txt
```

### 2. Install FreeSASA

ProtFlap uses FreeSASA for solvent-accessible surface area (SASA) calculations.

- Download: https://github.com/mittinatten/freesasa
- Build and install following the official instructions.
- Ensure FreeSASA is accessible through your system PATH.

---

## Preprocessing PDB Structures

Before prediction, protein structures must undergo energy minimization and energy analysis.

**Minimize a single structure:**

```bash
python preprocess.py minimize protein.pdb -k force.key
```

**Minimize multiple structures:**

```bash
python preprocess.py minimize *.pdb -k force.key
```

The preprocessing pipeline uses the Amber99SB force field with GB-HPMF implicit solvation and generates minimized PDB structures and residue-wise energy reports.

## Running ProtFlap Predictions

Use the minimized PDB structure as input:

```bash
python predict.py -i protein_min.pdb -o predictions
```

- `-i`: Input minimized PDB file (required).
- `-o`: Output directory (optional).

The output CSV contains:

- `residue`: Residue index.
- `predicted_rmsf_norm`: Continuous normalized flexibility prediction.
- `predicted_binary`: Binary classification of flexible (1) and non-flexible (0) residues.

If no output directory is specified, the prediction CSV is saved alongside the input PDB.

---

## Quickstart Example

A sample structure (`1cczA01.pdb`) is provided.

**Step 1. Preprocessing**

```bash
python preprocess.py minimize 1cczA01.pdb -k force.key
```

**Step 2. Prediction**

```bash
python predict.py -i 1cczA01_min.pdb -o predictions
```

**Note:** Always use the minimized PDB structure generated during preprocessing for ProtFlap predictions. GPU acceleration is available with compatible NVIDIA hardware and CUDA dependencies.
