"""
generate_toxprint.py
====================
Convert a tab-separated file (Sample_name + SMILES columns) into ToxPrint
fingerprints using pyCSRML + RDKit. No Java, no ChemoTyper install required.

Requirements
------------
    pip install pyCSRML rdkit-pypi   # or: conda install -c rdkit rdkit

Usage
-----
    python generate_toxprint.py your_file.txt
    python generate_toxprint.py your_file.txt --out-npz tox.npz --out-csv tox.csv

Output
------
  smiles_toxprint.npz   -- for BRANCH_TOXPRINT_FEATURES_PATH (recommended)
  smiles_toxprint.csv   -- columns: Sample_name, SMILES, + 729 ToxPrint columns

Config settings to paste in afterward:
  BRANCH_USE_TOXPRINT             = True
  BRANCH_TOXPRINT_FEATURES_PATH   = "smiles_toxprint.npz"
  BRANCH_TOXPRINT_KEY_COLUMN      = "SMILES"
  BRANCH_TOXPRINT_IN_DIM          = 729

Runtime (branch runner / external infer):
  On cache miss, ``branch_fingerprints`` calls ``compute_toxprint`` here (pyCSRML) — same
  vectors as the precomputed .npz when ``BRANCH_TOXPRINT_GENERATE_BACKEND=auto|pycsrml``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load_input(path: str) -> pd.DataFrame:
    """
    Load a tab-separated file with at least a SMILES column.
    Sample_name column is kept if present.
    Drops rows with missing/empty SMILES and deduplicates by SMILES.
    """
    p = Path(path)
    df = pd.read_csv(p, sep="\t", low_memory=False)

    # Normalise column names for lookup (keep originals)
    col_map = {c.lower(): c for c in df.columns}
    if "smiles" not in col_map:
        sys.exit(f"ERROR: {p.name} has no SMILES column. Found: {list(df.columns)}")

    smiles_col = col_map["smiles"]
    name_col   = col_map.get("sample_name")   # None if absent

    # Drop empty SMILES
    df = df[df[smiles_col].notna()].copy()
    df[smiles_col] = df[smiles_col].astype(str).str.strip()
    df = df[df[smiles_col] != ""].copy()

    # Deduplicate by SMILES, keeping first occurrence
    df = df.drop_duplicates(subset=smiles_col).reset_index(drop=True)

    print(f"Loaded {len(df)} unique SMILES from {p.name}")
    return df, smiles_col, name_col


def _mol_from_smiles_safe(smi: str):
    """
    Parse SMILES with a kekulization fallback.
    Some valid aromatic SMILES fail RDKit default kekulization; sanitizing
    without KEKULIZE usually recovers them for substructure matching.
    Returns None only if the SMILES is genuinely unparseable (e.g. truncated).
    """
    from rdkit import Chem
    from rdkit.Chem import SanitizeFlags

    mol = Chem.MolFromSmiles(smi, sanitize=False)
    if mol is None:
        return None
    try:
        Chem.SanitizeMol(mol)
        return mol
    except Exception:
        pass
    try:
        Chem.SanitizeMol(
            mol,
            sanitizeOps=SanitizeFlags.SANITIZE_ALL ^ SanitizeFlags.SANITIZE_KEKULIZE,
        )
        return mol
    except Exception:
        return None


def compute_toxprint(smiles_list: list, *, quiet: bool = False) -> tuple:
    """
    Compute 729-bit ToxPrint v2 fingerprints for each SMILES using pyCSRML.
    Returns (matrix [N, 729], feature_names [729]).
    Invalid/unparseable SMILES get an all-zero row with a warning.
    """
    try:
        from pyCSRML import Fingerprinter, TOXPRINT_PATH
    except ImportError as e:
        sys.exit(
            f"ERROR: Missing dependency - {e}\n"
            "Install with:  pip install pyCSRML\n"
            "(RDKit also required: pip install rdkit-pypi  or  conda install -c rdkit rdkit)"
        )

    fp = Fingerprinter(TOXPRINT_PATH)
    n_bits = fp.n_bits          # 729
    feature_names = None
    matrix = np.zeros((len(smiles_list), n_bits), dtype=np.float32)

    failed = 0
    for i, smi in enumerate(smiles_list):
        mol = _mol_from_smiles_safe(smi)
        if mol is None:
            if not quiet:
                print(f"  WARNING: could not parse SMILES at row {i}: {smi!r} -- row set to zeros")
            failed += 1
            continue
        arr, names = fp.fingerprint(mol)
        matrix[i] = arr.astype(np.float32)
        if feature_names is None:
            feature_names = list(names)

    if feature_names is None:
        feature_names = [f"toxprint_{j}" for j in range(n_bits)]

    if not quiet:
        print(f"Computed ToxPrint fingerprints: {len(smiles_list)} compounds x {n_bits} bits"
              + (f"  ({failed} parse failures -> all-zero rows)" if failed else ""))
    return matrix, feature_names


def save_npz(smiles_list, matrix, feature_names, out_npz):
    """
    Save .npz readable by load_branch_toxprint_features():
      'SMILES'        -> id array  (BRANCH_TOXPRINT_KEY_COLUMN = 'SMILES')
      'X'             -> float32 feature matrix  [N, 729]
      'feature_names' -> bit labels for reference
    """
    np.savez_compressed(
        out_npz,
        SMILES=np.array(smiles_list, dtype=object),
        X=matrix,
        feature_names=np.array(feature_names, dtype=object),
    )
    print(f"\nSaved: {out_npz}")
    _print_config(out_npz, matrix.shape[1])


def save_csv(df_meta: pd.DataFrame, smiles_col: str, name_col,
             matrix: np.ndarray, feature_names: list, out_csv: Path):
    """
    Save wide CSV: Sample_name (if present), SMILES, then one column per bit.
    """
    feat_df = pd.DataFrame(matrix, columns=feature_names)

    # Build left-hand id columns in a defined order
    id_cols = pd.DataFrame()
    if name_col is not None:
        id_cols["Sample_name"] = df_meta[name_col].values
    id_cols["SMILES"] = df_meta[smiles_col].values

    out = pd.concat([id_cols.reset_index(drop=True),
                     feat_df.reset_index(drop=True)], axis=1)
    out.to_csv(out_csv, index=False)
    print(f"\nSaved: {out_csv}")
    _print_config(out_csv, matrix.shape[1])


def _print_config(path, n_bits):
    print("  Paste these into your config:")
    print(f"    BRANCH_USE_TOXPRINT             = True")
    print(f"    BRANCH_TOXPRINT_FEATURES_PATH   = '{path}'")
    print(f"    BRANCH_TOXPRINT_KEY_COLUMN      = 'SMILES'")
    print(f"    BRANCH_TOXPRINT_IN_DIM          = {n_bits}")


def main():
    ap = argparse.ArgumentParser(
        description="Generate ToxPrint fingerprints from a tab-separated Sample_name/SMILES file.",
    )
    ap.add_argument("input", help="Tab-separated file with Sample_name and SMILES columns")
    ap.add_argument("--out-npz", default="smiles_toxprint.npz", metavar="PATH",
                    help="Output .npz path (default: smiles_toxprint.npz). Pass '' to skip.")
    ap.add_argument("--out-csv", default="smiles_toxprint.csv", metavar="PATH",
                    help="Output .csv path (default: smiles_toxprint.csv). Pass '' to skip.")
    args = ap.parse_args()

    df, smiles_col, name_col = load_input(args.input)
    if len(df) == 0:
        sys.exit("ERROR: No valid SMILES found in input file.")

    smiles_list = df[smiles_col].tolist()
    matrix, feature_names = compute_toxprint(smiles_list)

    if args.out_npz:
        save_npz(smiles_list, matrix, feature_names, Path(args.out_npz))
    if args.out_csv:
        save_csv(df, smiles_col, name_col, matrix, feature_names, Path(args.out_csv))


if __name__ == "__main__":
    main()

