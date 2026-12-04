"""
Tox21 Assay Response Prediction Model

A transformer-based model for predicting toxicity assay responses using
dose-response curves. Implements masked response prediction with auxiliary
tasks for assay outcome classification and AC50 regression.

Author: [Your Name]
Date: 2025-01-23
Last Modified: 2026-02-16
"""

import argparse
import json
import os
import math
import pickle
import random
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    average_precision_score,
    roc_auc_score,
)

import logging

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    plt = None  # type: ignore

try:
    import umap
except Exception:  # ImportError, or numba/umap init failures in some environments
    umap = None  # type: ignore

import sys


def _ensure_package_dir_on_path() -> None:
    """Ensure this directory is on sys.path for sibling imports (config, runtime)."""
    pkg = str(Path(__file__).resolve().parent)
    if pkg not in sys.path:
        sys.path.insert(0, pkg)


_ensure_package_dir_on_path()

# ============================================================================
# Configuration
# ============================================================================

class Config:
    """Central configuration for all hyperparameters and paths."""
    
    # Paths
    DATA_PATH = Path(__file__).resolve().parents[1] / "Data" / "combined.txt"
    RESULT_DIR = Path(__file__).resolve().parents[1] / "Results"
    MODEL_OUTPUT_DIR = RESULT_DIR / "assay_backbone"
    PKL_PATH = MODEL_OUTPUT_DIR / "PKLs" / "splits.pk"
    # Optional: path to chemical table (Tox21_id, SMILES) if SMILES not in DATA_PATH
    CHEM_TABLE_PATH = None  # e.g. MODEL_OUTPUT_DIR / "embeddings" / "chem_table.csv"
    
    LOG_PATH = MODEL_OUTPUT_DIR / "log.csv"
    PROBE_PATH = MODEL_OUTPUT_DIR / "probe.csv"
    REPORT_PATH = MODEL_OUTPUT_DIR / "report.csv"
    EVALUATE_PATH = MODEL_OUTPUT_DIR / "test_evaluate.csv"
    PROBED_MODEL_PATH = MODEL_OUTPUT_DIR / "assay_backbone_best_probed.pt"
    
    # Model checkpoints
    BEST_MODEL_PATH = MODEL_OUTPUT_DIR / "assay_backbone_best.pt"    # Best from train/val split
    LAST_MODEL_PATH = MODEL_OUTPUT_DIR / "assay_backbone_last.pt"    # Last epoch from train/val
    FOUNDATION_MODEL_PATH = MODEL_OUTPUT_DIR / "foundation_model.pt" # Trained on 100% data
    
    # Data parameters
    SEP = "\t"
    MIN_VALID_POINTS = 12  # Minimum valid points out of 15
    
    # Model architecture (CLS and dr_tokens from this backbone are 768-dim; ensemble script may use chem_dim=384 and projects dr 768->384)
    HIDDEN_SIZE = 768
    CAT_EMB_SIZE = 32
    DOSE_MLP_HID = 256
    RESP_MLP_HID = 256
    NUM_LAYERS = 4
    NUM_HEADS = 8
    DROPOUT = 0.1

    # Assay transformer improvements (ablation / tuning; defaults preserve original behavior)
    ASSAY_USE_POSITION_EMB = False   # not needed: log10(dose) already encodes position; set True only to ablate
    ASSAY_NORM_FIRST = True          # pre-norm in transformer (often more stable than post-norm)
    ASSAY_ACTIVATION = "gelu"        # "relu" (original) or "gelu"
    ASSAY_PROTOCOL_EMB_SIZE = 64     # if set, protocol uses larger embedding then project to hidden (None = use CAT_EMB_SIZE)
    ASSAY_DIM_FEEDFORWARD = None     # if set, override 4*HIDDEN_SIZE (e.g. 2048 or 3072 for capacity)
    ASSAY_NUM_LAYERS = 6             # possibly to 8
    ASSAY_DR_MLP_HID = 512           # if set, override DOSE_MLP_HID/RESP_MLP_HID (wider dose/response pathway)
    ASSAY_DR_OUTCOME_WEIGHT = 0.1    # auxiliary outcome loss from mean-pool(dr_tokens) so dr_tokens get outcome gradient; 0 = off
    ASSAY_DR_AC50_WEIGHT = 0.1       # auxiliary AC50 regression loss from mean-pool(dr_tokens); 0 = off
    LAMBDA = 0.1                     # weight for CLS outcome loss in pretraining; 0 = masked loss only (pure curve representation)
    # Ablation: omit assay_ctx from DR token construction so the transformer cannot recover
    # protocol identity from DR token residuals. assay_ctx still flows into CLS.
    # Use with --shuffle-assay-context for a stronger assay-identity null control.
    # Set True via --zero-dr-assay-ctx before backbone construction; False preserves original behavior.
    ASSAY_ZERO_DR_ASSAY_CTX = False

    # Training parameters
    BATCH_SIZE = 4096
    EPOCHS = 50
    EPOCHS_PROBE = 5
    LR = 1e-4
    WEIGHT_DECAY = 1e-4
    MASK_RATIO = 0.2
    AGONIST_WEIGHT = 1.0             # weight for agonist
    ANTAGONIST_WEIGHT = 1.0          # weight for antagonist
    FOCAL_GAMMA = 2.0                # focal loss focusing parameter
    # Phase 1 train subset only (grouped_split_by_smiles then subsample_train_df). Foundation (Phases 5–6) always uses 100% of df_qc regardless of this.
    RANDOM_TRAINING = 1.0

    # Skip outcome/AC50 probe phases (Phases 2–4) when outcome and AC50 are done in the ensemble script
    RUN_PROBE_PHASES = True          # True = run train_outcome_probe, train_ac50_probe, AC50ProbeEvaluator (for reporting)

    # Phase 6: also write per-replicate (curve-level) CLS + dr_tokens PKLs alongside assay_cls_agg_*.pkl
    SAVE_PER_CURVE_ASSAY_EMBEDDINGS = True
    
    # System parameters
    NUM_WORKERS = 16
    SEED = 42
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Replicate-level inactive QC (before outcome_collapsed / aggregation in ensemble scripts).
    # False (default): Curve_class2 magnitude 4 → force Assay_outcome='inactive', AC50=nan (legacy Tox21 fix).
    # True: trust inactive only when BOTH floor(|Curve_class2|)==4 AND Assay_outcome=='inactive';
    #       otherwise set Assay_outcome to 'inconclusive' (→ unknown after collapse). Also demotes
    #       assay 'inactive' without CC2 mag 4 to inconclusive.
    STRICT_INACTIVE_REPLICATE_QC = True

    # When True, coarse filter_qc keeps Curve_class2 floor magnitude 5 (±5.0 flat curves).
    ALLOW_CC2_MAGNITUDE_5 = False

    # Replicate→curve aggregation (mirror ProtocolConfig.OUTCOME_AGGREGATION_MODE in config.py).
    # "plurality" — vote across all four classes (legacy).
    # "consensus_inactive_ignore_inactive_for_active" — inactive only if all usable replicates are inactive;
    #   else plurality among active classes only (inactive ignored for the vote). Pooling: winning class only.
    # "consensus_active_majority_clear_active" — same pooling as above, but actives must outnumber inactives
    #   among usable replicates; then unique plurality among active classes only. Ties or no active majority → unknown.
    OUTCOME_AGGREGATION_MODE = "consensus_active_majority_clear_active"
    # Mirrored from ``config.ProtocolConfig`` — edit USE_CC2 only in ``config.py``.
    USE_CC2 = "loose"


# Keep assay-backbone preprocessing/aggregation knobs aligned with mc_ensemble config when available.
_ProtocolConfig = None
try:
    from config import ProtocolConfig as _ProtocolConfig  # type: ignore
except Exception:
    _ProtocolConfig = None

if _ProtocolConfig is not None:
    for _name in (
        "MIN_VALID_POINTS",
        "STRICT_INACTIVE_REPLICATE_QC",
        "OUTCOME_AGGREGATION_MODE",
        "USE_CC2",
    ):
        if hasattr(_ProtocolConfig, _name):
            setattr(Config, _name, getattr(_ProtocolConfig, _name))


# ============================================================================
# Utility Functions
# ============================================================================

def set_seed(seed: int = Config.SEED, *, deterministic_cuda: bool = True) -> None:
    """Set random seeds for reproducibility.

    When ``deterministic_cuda`` is True, disables cuDNN benchmark and uses deterministic algorithms where supported.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_cuda:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_directory(path: Path, *, name: str = "directory") -> None:
    """Create directory if missing; raise clear error if path exists as non-directory."""
    p = Path(path)
    if p.exists() and not p.is_dir():
        raise RuntimeError(
            f"{name} path exists but is not a directory: {p}. "
            "Please remove/rename that file path or update Config paths."
        )
    p.mkdir(parents=True, exist_ok=True)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """
    Count total and trainable parameters in a model.
    
    Returns:
        Tuple of (total_params, trainable_params)
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


NONMECH_CLASS_ACTIVE = 0
NONMECH_CLASS_INACTIVE = 1


# ============================================================================
# Data Loading and Preprocessing
# ============================================================================

def read_data(path: Path) -> pd.DataFrame:
    """
    Read combined toxicity data file.
    
    Args:
        path: Path to the data file
        
    Returns:
        DataFrame with 'Unknown' values treated as missing
    """
    df = pd.read_csv(
        path,
        sep=Config.SEP,
        na_values=["Unknown"],
        keep_default_na=True,
        low_memory=False
    )
    return df


def _qc_cc2_magnitudes() -> tuple[int, ...]:
    """Allowed floor(|Curve_class2|) values for coarse QC (filter_qc)."""
    mags: list[int] = [1, 2, 3, 4]
    if bool(getattr(Config, "ALLOW_CC2_MAGNITUDE_5", False)):
        mags.append(5)
    return tuple(mags)


def filter_qc(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply quality control filters to the dataset.
    
    Keeps curves with:
    - Curve_class2 magnitude in {1, 2, 3, 4} (and 5 when Config.ALLOW_CC2_MAGNITUDE_5)
    - At least MIN_VALID_POINTS non-missing responses
    Does NOT apply the stricter teacher-head / aggregation Curve_class2 subset here; that stricter
    subset is used later only for supervised outcome-style losses / probe heads.
    
    Args:
        df: Input dataframe
        
    Returns:
        Filtered dataframe
    """
    df = df.copy()
    df['Curve_class2'] = pd.to_numeric(df['Curve_class2'], errors='coerce')
    
    cc2_floor = np.floor(np.abs(np.asarray(df['Curve_class2'].values, dtype=float)))
    mask_cc = np.isin(cc2_floor, list(_qc_cc2_magnitudes()))
    
    # Filter by valid response count
    resp_cols = [f"DATA{i}" for i in range(15)]
    for col in resp_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    n_valid_resp = df[resp_cols].notna().sum(axis=1).values
    mask_valid = (n_valid_resp >= Config.MIN_VALID_POINTS)
    
    mask_keep = mask_cc & mask_valid
    df_qc = df[mask_keep].reset_index(drop=True)
    return df_qc


def ensure_is_ratio(df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive 'is_ratio' from Sample_data_type: 1 if value starts with 'ratio', else 0.
    Collapses Sample_data_type to avoid redundancy with Mode and Technology.
    """
    df = df.copy()
    if "Sample_data_type" not in df.columns:
        df["is_ratio"] = 0
        return df
    sdt = df["Sample_data_type"].astype(str).str.strip().str.lower()
    df["is_ratio"] = np.where(sdt.str.startswith("ratio"), 1, 0)
    return df


def ensure_smiles(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure dataframe has a SMILES column (required for split and downstream prediction).
    If missing, merge from Config.CHEM_TABLE_PATH (must have Tox21_id, SMILES).
    """
    df = df.copy()
    if "SMILES" in df.columns and df["SMILES"].notna().any():
        df["SMILES"] = df["SMILES"].astype(str).str.strip()
        return df
    chem_path = getattr(Config, "CHEM_TABLE_PATH", None)
    if chem_path is not None and Path(chem_path).exists():
        chem = pd.read_csv(chem_path)
        if "Tox21_id" in chem.columns and "SMILES" in chem.columns:
            df = df.merge(chem[["Tox21_id", "SMILES"]].drop_duplicates("Tox21_id"), on="Tox21_id", how="left")
            df["SMILES"] = df["SMILES"].astype(str).str.strip()
            logging.info(f"Merged SMILES from {chem_path}")
            return df
    raise ValueError(
        "SMILES column required for split and prediction. "
        "Add SMILES to the data file or set Config.CHEM_TABLE_PATH to a CSV with Tox21_id, SMILES."
    )


def clear_ac50_for_flat_curve_class2(df: pd.DataFrame) -> pd.DataFrame:
    """
    Set AC50 to NaN for every row with floor(|Curve_class2|) == 4 (Tox21 flat / inactive curve class).

    Call this after any QC that may leave AC50 populated on flat curves. Used by
    ``enforce_curve_class_consistency`` and can be imported by other pipelines (mc_ensemble, etc.).
    """
    if df is None or len(df) == 0:
        return df
    if "Curve_class2" not in df.columns or "AC50" not in df.columns:
        return df
    df["Curve_class2"] = pd.to_numeric(df["Curve_class2"], errors="coerce")
    df["AC50"] = pd.to_numeric(df["AC50"], errors="coerce")
    cc2_floor_abs = np.floor(np.abs(df["Curve_class2"].values))
    mask_cc4 = cc2_floor_abs == 4
    if mask_cc4.any():
        df.loc[mask_cc4, "AC50"] = np.nan
    return df


def apply_curve_class_sign_outcome_qc(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tox21 sign convention: agonist curves expect Curve_class2 >= 0; antagonist expect < 0.
    Mismatches → Assay_outcome 'inconclusive' (→ unknown / outcome_label -1) and AC50 cleared.
    """
    if df is None or len(df) == 0 or "Assay_outcome" not in df.columns or "Curve_class2" not in df.columns:
        return df
    cc2 = pd.to_numeric(df["Curve_class2"], errors="coerce")
    ao = df["Assay_outcome"]

    def _is_agonist_label(x) -> bool:
        if pd.isna(x):
            return False
        s = str(x).strip().lower()
        return "agonist" in s and "antagonist" not in s

    is_agonist = ao.map(_is_agonist_label)
    is_antagonist = ao.astype(str).str.contains("antagonist", case=False, na=False)

    m_agonist_neg = is_agonist & (cc2 < 0)
    m_antagonist_pos = is_antagonist & (cc2 > 0) & cc2.notna()
    m = m_agonist_neg | m_antagonist_pos
    if m.any():
        logging.info(
            "Curve_class sign QC: agonist+Curve_class2<0 → %s rows; antagonist+Curve_class2>0 → %s rows "
            "(Assay_outcome→inconclusive, AC50→nan)",
            int(m_agonist_neg.sum()),
            int(m_antagonist_pos.sum()),
        )
        df.loc[m, "Assay_outcome"] = "inconclusive"
        if "AC50" in df.columns:
            df["AC50"] = pd.to_numeric(df["AC50"], errors="coerce")
            df.loc[m, "AC50"] = np.nan
    return df


def enforce_curve_class_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """
    Align Curve_class2 magnitude 4 with inactive labels.

    Default (STRICT_INACTIVE_REPLICATE_QC=False): for |Curve_class2| floor-magnitude 4, set
    Assay_outcome to 'inactive' and AC50 to nan (legacy Tox21 consistency).

    Strict (STRICT_INACTIVE_REPLICATE_QC=True): inactive is trusted only when BOTH CC2 mag 4 and
    Assay_outcome is already 'inactive'; CC4 without inactive assay → inconclusive; inactive assay
    without CC4 → inconclusive (maps to unknown via collapse_outcome).
    All CC2 magnitude-4 (flat) rows have AC50 set to NaN via ``clear_ac50_for_flat_curve_class2``.

    After inactive/CC4 rules, ``apply_curve_class_sign_outcome_qc``: agonist with Curve_class2<0 or
    antagonist with Curve_class2>0 → inconclusive and AC50 nan.
    """
    df = df.copy()
    df["Curve_class2"] = pd.to_numeric(df["Curve_class2"], errors="coerce")
    cc2_floor_abs = np.floor(np.abs(df["Curve_class2"].values))
    mask_cc4 = cc2_floor_abs == 4

    strict = bool(getattr(Config, "STRICT_INACTIVE_REPLICATE_QC", False))
    if "Assay_outcome" not in df.columns:
        if not strict and mask_cc4.any():
            n_cc4 = int(mask_cc4.sum())
            logging.info(
                f"Enforcing consistency for {n_cc4:,} Curve_class2 magnitude-4 curves "
                "(Assay_outcome='inactive', AC50=nan); no Assay_outcome column for strict QC."
            )
            df.loc[mask_cc4, "Assay_outcome"] = "inactive"
        return clear_ac50_for_flat_curve_class2(df)

    if "AC50" in df.columns:
        df["AC50"] = pd.to_numeric(df["AC50"], errors="coerce")

    ao = df["Assay_outcome"]
    is_inactive_assay = ao.apply(
        lambda x: False if pd.isna(x) else str(x).strip().lower() == "inactive"
    )

    if strict:
        n_cc4 = int(mask_cc4.sum())
        valid_inactive = mask_cc4 & is_inactive_assay
        n_valid = int(valid_inactive.sum())
        cc4_not_inactive = mask_cc4 & ~is_inactive_assay
        inactive_not_cc4 = ~mask_cc4 & is_inactive_assay
        n_cc4_bad = int(cc4_not_inactive.sum())
        n_inactive_bad = int(inactive_not_cc4.sum())
        logging.info(
            "STRICT_INACTIVE_REPLICATE_QC: CC2 mag-4 rows=%s; trusted inactive (CC4+inactive assay)=%s; "
            "CC4→inconclusive (assay not inactive)=%s; inactive assay→inconclusive (not CC4)=%s",
            n_cc4,
            n_valid,
            n_cc4_bad,
            n_inactive_bad,
        )
        df.loc[cc4_not_inactive, "Assay_outcome"] = "inconclusive"
        df.loc[inactive_not_cc4, "Assay_outcome"] = "inconclusive"
        df = apply_curve_class_sign_outcome_qc(df)
        return clear_ac50_for_flat_curve_class2(df)

    if not mask_cc4.any():
        df = apply_curve_class_sign_outcome_qc(df)
        return clear_ac50_for_flat_curve_class2(df)
    n_cc4 = int(mask_cc4.sum())
    logging.info(
        f"Enforcing consistency for {n_cc4:,} Curve_class2 magnitude-4 curves (Assay_outcome='inactive', AC50=nan)"
    )
    df.loc[mask_cc4, "Assay_outcome"] = "inactive"
    df = apply_curve_class_sign_outcome_qc(df)
    return clear_ac50_for_flat_curve_class2(df)


def build_vocab(
    series: pd.Series,
    add_unknown: bool = True,
    unknown_token: str = "Unknown"
) -> Dict[str, int]:
    """
    Build a string-to-index vocabulary from a pandas Series.
    
    Args:
        series: Input series with categorical values
        add_unknown: Whether to add an unknown token
        unknown_token: Token to use for unknown values
        
    Returns:
        Dictionary mapping values to indices
    """
    vals = series.astype(str).str.strip().tolist()
    uniq = sorted(set(vals))
    
    if add_unknown and unknown_token not in uniq:
        uniq = [unknown_token] + uniq
        
    return {v: i for i, v in enumerate(uniq)}


def to_idx(vocab: Dict[str, int], value: Any) -> int:
    """
    Safely map a value to its vocabulary index.
    
    Args:
        vocab: Vocabulary dictionary
        value: Value to map
        
    Returns:
        Index in vocabulary
        
    Raises:
        KeyError: If value not in vocab and no Unknown token exists
    """
    s = str(value).strip()
    
    if s in vocab:
        return vocab[s]
    if "Unknown" in vocab:
        return vocab["Unknown"]
    if "unknown" in vocab:
        return vocab["unknown"]
        
    raise KeyError(f"Value {s!r} not in vocab and no Unknown entry.")


def grouped_split_by_smiles(
    df: pd.DataFrame,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    seed: int = Config.SEED,
    stratify_by_outcome: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split data by SMILES to prevent leakage.

    All rows with the same SMILES go to the same split (for downstream prediction by chemical).
    When stratify_by_outcome=True, splits SMILES so that ~15% of SMILES that have each
    outcome (e.g. active antagonist) go to val and ~15% to test, so val and test have
    similar outcome counts.

    Args:
        df: Input dataframe (must have SMILES column)
        train_frac: Fraction for training
        val_frac: Fraction for validation
        seed: Random seed
        stratify_by_outcome: If True and Assay_outcome present, stratify so val/test get ~15% per outcome

    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    rng = np.random.default_rng(seed)
    df_smiles_series = df["SMILES"].dropna().astype(str).str.strip()
    df_smiles_series = df_smiles_series[df_smiles_series.str.len() > 0]
    smiles_unique_all = df_smiles_series.unique()

    if stratify_by_outcome and "Assay_outcome" in df.columns:
        # Stratify so val/test get ~15% of SMILES that have each key outcome (e.g. active antagonist).
        # Assign each SMILES to one stratum so each SMILES is in exactly one split.
        # Stratum = has_primary_outcome (1 if SMILES has any "active antagonist" row, else 0).
        outcome_col = df["Assay_outcome"].astype(str).str.strip()
        df_work = df[["SMILES"]].copy()
        df_work["SMILES"] = df_work["SMILES"].astype(str).str.strip()
        df_work = df_work[df_work["SMILES"].str.len() > 0]
        df_work["outcome"] = outcome_col.reindex(df_work.index)
        primary_outcome = "active antagonist"
        # Per SMILES: has_primary = True if any row has outcome "active antagonist"
        smiles_to_stratum = df_work.groupby("SMILES")["outcome"].agg(
            lambda s: (s == primary_outcome).any()
        )
        train_smiles = set()
        val_smiles = set()
        test_smiles = set()
        for _stratum, smiles_series in smiles_to_stratum.groupby(smiles_to_stratum):
            smiles_list = smiles_series.index.tolist()
            rng.shuffle(smiles_list)
            n = len(smiles_list)
            n_tr = int(train_frac * n)
            n_va = int(val_frac * n)
            train_smiles.update(smiles_list[:n_tr])
            val_smiles.update(smiles_list[n_tr : n_tr + n_va])
            test_smiles.update(smiles_list[n_tr + n_va :])
        # SMILES not in smiles_to_stratum: split randomly
        assigned = train_smiles | val_smiles | test_smiles
        unassigned = [s for s in smiles_unique_all if s not in assigned]
        if unassigned:
            rng.shuffle(unassigned)
            n = len(unassigned)
            n_tr = int(train_frac * n)
            n_va = int(val_frac * n)
            train_smiles.update(unassigned[:n_tr])
            val_smiles.update(unassigned[n_tr : n_tr + n_va])
            test_smiles.update(unassigned[n_tr + n_va :])
    else:
        smiles_unique = np.array(smiles_unique_all)
        rng.shuffle(smiles_unique)
        n_total = len(smiles_unique)
        n_train = int(train_frac * n_total)
        n_val = int(val_frac * n_total)
        train_smiles = set(smiles_unique[:n_train])
        val_smiles = set(smiles_unique[n_train : n_train + n_val])
        test_smiles = set(smiles_unique[n_train + n_val :])

    # Verify no overlap
    assert train_smiles.isdisjoint(val_smiles), "train/val overlap"
    assert train_smiles.isdisjoint(test_smiles), "train/test overlap"
    assert val_smiles.isdisjoint(test_smiles), "val/test overlap"

    df_smiles = df["SMILES"].astype(str).str.strip()
    train_df = df[df_smiles.isin(train_smiles)].reset_index(drop=True)
    val_df = df[df_smiles.isin(val_smiles)].reset_index(drop=True)
    test_df = df[df_smiles.isin(test_smiles)].reset_index(drop=True)

    # Save splits
    if Config.PKL_PATH is not None:
        Config.PKL_PATH.parent.mkdir(parents=True, exist_ok=True)
        splits = {
            "seed": seed,
            "train_smiles": list(train_smiles),
            "val_smiles": list(val_smiles),
            "test_smiles": list(test_smiles),
        }
        with open(Config.PKL_PATH, "wb") as f:
            pickle.dump(splits, f)
        logging.info(f"Saved splits to {Config.PKL_PATH}")

    return train_df, val_df, test_df


def subsample_train_df(
    train_df: pd.DataFrame,
    frac: float = Config.RANDOM_TRAINING,
    seed: int = Config.SEED
) -> pd.DataFrame:
    """
    Randomly subsample training data by SMILES.

    Args:
        train_df: Training dataframe (must have SMILES column)
        frac: Fraction of samples to keep
        seed: Random seed

    Returns:
        Subsampled dataframe
    """
    rng = np.random.default_rng(seed)

    train_smiles_unique = train_df["SMILES"].dropna().astype(str).str.strip()
    train_smiles_unique = train_smiles_unique[train_smiles_unique.str.len() > 0].unique()
    n_total = len(train_smiles_unique)
    n_sub = max(1, int(round(frac * n_total)))

    sub_smiles = rng.choice(train_smiles_unique, size=n_sub, replace=False)
    df_smiles = train_df["SMILES"].astype(str).str.strip()
    sub_train_df = train_df[df_smiles.isin(sub_smiles)].reset_index(drop=True)

    logging.info(f"Subsampled {n_sub}/{n_total} SMILES "
          f"({frac*100:.1f}%), rows: {len(sub_train_df)}")

    return sub_train_df


def winsorize_normalize(
    train_df: pd.DataFrame,
    q_low: float = 0.01,
    q_high: float = 0.99
) -> Dict[str, Tuple[float, float, float, float]]:
    """
    Compute per-protocol response normalization with winsorization.
    
    Args:
        train_df: Training dataframe
        q_low: Lower quantile for winsorization
        q_high: Upper quantile for winsorization
        
    Returns:
        Dictionary mapping protocol_name to (mean, std, low, high)
    """
    resp_cols = [f"DATA{i}" for i in range(15)]
    norm_stats = {}
    
    for protocol, sub_df in train_df.groupby("Protocol_name"):
        vals = sub_df[resp_cols].to_numpy().astype(float)
        vals = vals[~np.isnan(vals)]
        
        if vals.size == 0:
            norm_stats[protocol] = (0.0, 1.0, -np.inf, np.inf)
            continue
        
        # Winsorization bounds
        low = np.quantile(vals, q_low)
        high = np.quantile(vals, q_high)
        if low > high:
            low, high = min(low, high), max(low, high)
        
        vals_clip = np.clip(vals, low, high)
        mean = float(vals_clip.mean())
        std = float(vals_clip.std())
        
        if std == 0 or np.isnan(std):
            std = 1.0
        
        norm_stats[protocol] = (mean, std, float(low), float(high))
    
    return norm_stats


# ============================================================================
# Dataset
# ============================================================================

class AssayDataset(Dataset):
    """Dataset for toxicity assay dose-response curves."""
    
    def __init__(
        self,
        df: pd.DataFrame,
        vocabs: Dict[str, Dict[str, int]],
        norm_stats: Dict[str, Tuple[float, float, float, float]]
    ):
        """
        Initialize dataset.
        
        Args:
            df: Dataframe with one row per curve
            vocabs: Vocabulary dictionaries for categorical fields
            norm_stats: Normalization statistics from training data
        """
        self.df = df.reset_index(drop=True)
        self.vocabs = vocabs
        self.norm_stats = norm_stats
        self._add_branch_labels_inplace()

    def _add_branch_labels_inplace(self) -> None:
        """Attach branch teacher labels once per dataset using the same rules as the branch runner."""
        import tox21_mc_protocol_runtime as mc

        # Sync mc's CC2 constants to match this module's current ALLOWED_CURVE_CLASS2_FOR_AGG
        # (set by --use-cc2 / _apply_use_cc2 before any AssayDataset is built). Without this,
        # branch labels use mc's frozen-at-import copies while training loss masks use this
        # module's globals — a mismatch that inflates active labels under --use-cc2 strict and
        # corrupts probe training. Train / val / test (and foundation full_df) each construct
        # a dataset and call here; ALLOWED is stable across those calls, so repeated sync is correct.
        _sync_mc_assay_curve_class_constants(mc)

        if "outcome_collapsed" not in self.df.columns and "Assay_outcome" in self.df.columns:
            self.df["outcome_collapsed"] = self.df["Assay_outcome"].apply(collapse_outcome)
        branch_is_mech, mech3, nonmech2 = mc.compute_branch_label_arrays(self.df, emit_mode_warnings=False)
        self.df["branch_is_mech"] = branch_is_mech
        self.df["mech3_label"] = mech3
        self.df["nonmech2_label"] = nonmech2
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single sample."""
        row = self.df.iloc[idx]
        
        # Categorical indices
        proto_idx = to_idx(self.vocabs["Protocol_name"], row["Protocol_name"])
        cat_idx = to_idx(self.vocabs["Target_category"], row["Target_category"])
        ctype_idx = to_idx(self.vocabs["Cell_type"], row["Cell_type"])
        mode_idx = to_idx(self.vocabs["Mode"], row["Mode"])
        tech_idx = to_idx(self.vocabs["Technology"], row["Technology"])
        sdt_idx = to_idx(self.vocabs["is_ratio"], row["is_ratio"])
        cat_idxs = np.array(
            [proto_idx, cat_idx, ctype_idx, mode_idx, tech_idx, sdt_idx],
            dtype=np.int64
        )
        
        # Doses (log10 transformed)
        doses = np.array([row[f"CONC{i}"] for i in range(15)], dtype=float)
        dose_valid_mask = ~np.isnan(doses)
        
        doses_safe = doses.copy()
        doses_safe[~dose_valid_mask] = 1.0
        doses_safe[doses_safe <= 0] = 1e-15
        log_dose = np.log10(doses_safe)
        
        # Responses (normalized)
        resps = np.array([row[f"DATA{i}"] for i in range(15)], dtype=float)
        resp_valid_mask = ~np.isnan(resps)
        
        proto_name = str(row["Protocol_name"]).strip()
        mean, std, low, high = self.norm_stats.get(
            proto_name,
            (0.0, 1.0, -np.inf, np.inf)
        )
        
        resps_clip = np.clip(resps, low, high)
        resp_norm = (resps_clip - mean) / std
        resp_norm = np.where(resp_valid_mask, resp_norm, 0.0)
        
        # Curve class (regression target). Tox21 codes are one-decimal (e.g. 1.1, 2.3); float32 cannot
        # represent them exactly, so round before tensor/whitelist checks or aggregation isin() will drop
        # every 1.x/2.x replicate and only {±3, ±4} survive — mis-bucketing CLS viz to flat_+4.
        cc2 = row["Curve_class2"]
        curve_class2 = round(float(cc2), 1) if not pd.isna(cc2) else 0.0
        
        # Assay outcome (4-class collapsed biological target). 'unknown' → -1 (ignored in supervised loss).
        outcome_str = row.get("outcome_collapsed", row["Assay_outcome"])
        if pd.isna(outcome_str):
            outcome_idx = -1
        else:
            s = str(outcome_str).strip()
            if s == "unknown":
                outcome_idx = -1
            else:
                outcome_idx = to_idx(self.vocabs["Assay_outcome"], s)

        # Collapsed label for replicate→curve aggregation (same as collapse_outcome on Assay_outcome).
        oc_for_agg = collapse_outcome(row.get("outcome_collapsed", row.get("Assay_outcome")))
        
        # AC50 (log10 transformed)
        ac50_log = row["ac50_log"]
        
        return {
            "cat_idxs": torch.from_numpy(cat_idxs),
            "log_dose": torch.from_numpy(log_dose).float(),
            "resp_norm": torch.from_numpy(resp_norm).float(),
            "resp_valid_mask": torch.from_numpy(resp_valid_mask.astype(bool)),
            # float64: float32 cannot store Tox21 CC2 codes (1.1, 2.3, …) exactly; see curve_class2 note above.
            "curve_class2": torch.tensor(curve_class2, dtype=torch.float64),
            "assay_outcome_idx": torch.tensor(outcome_idx, dtype=torch.int64),
            "branch_is_mech": torch.tensor(int(row.get("branch_is_mech", -1)), dtype=torch.int64),
            "mech3_label": torch.tensor(int(row.get("mech3_label", -1)), dtype=torch.int64),
            "nonmech2_label": torch.tensor(int(row.get("nonmech2_label", -1)), dtype=torch.int64),
            "Tox21_id": str(row["Tox21_id"]).strip(),
            "SMILES": str(row["SMILES"]).strip(),
            "Protocol_name": proto_name,
            "ac50_log": torch.tensor(ac50_log, dtype=torch.float32),
            "outcome_collapsed": oc_for_agg,
            "dataset_idx": idx,
        }


def collate_fn(batch: List[Dict]) -> Dict[str, Any]:
    """
    Collate function for DataLoader.
    
    Args:
        batch: List of samples from __getitem__
        
    Returns:
        Dictionary of batched tensors
    """
    return {
        "cat_idxs": torch.stack([b["cat_idxs"] for b in batch], dim=0),
        "log_dose": torch.stack([b["log_dose"] for b in batch], dim=0),
        "resp_norm": torch.stack([b["resp_norm"] for b in batch], dim=0),
        "resp_valid_mask": torch.stack([b["resp_valid_mask"] for b in batch], dim=0),
        "curve_class2": torch.stack([b["curve_class2"] for b in batch], dim=0),
        "assay_outcome_idx": torch.stack([b["assay_outcome_idx"] for b in batch], dim=0),
        "branch_is_mech": torch.stack([b["branch_is_mech"] for b in batch], dim=0),
        "mech3_label": torch.stack([b["mech3_label"] for b in batch], dim=0),
        "nonmech2_label": torch.stack([b["nonmech2_label"] for b in batch], dim=0),
        "SMILES": [b["SMILES"] for b in batch],
        "Protocol_name": [b["Protocol_name"] for b in batch],
        "Tox21_id": [b["Tox21_id"] for b in batch],
        "ac50_log": torch.stack([b["ac50_log"] for b in batch], dim=0),
        "outcome_collapsed": [b["outcome_collapsed"] for b in batch],
        "dataset_idx": [b["dataset_idx"] for b in batch],
    }


class FocalLoss(nn.Module):
    """Focal Loss for outcome classification: down-weights easy examples, helps minority classes."""
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha  # per-class weights (tensor of shape num_classes)
        self.gamma = gamma

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = nn.functional.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce)
        focal = ((1 - pt) ** self.gamma) * ce
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal = alpha_t * focal
        return focal.mean()


# ============================================================================
# Model Architecture
# ============================================================================

class AssayTransformer(nn.Module):
    """Transformer model for assay response prediction."""
    
    def __init__(
        self,
        vocabs: Dict[str, Dict[str, int]],
        hidden_size: int = Config.HIDDEN_SIZE,
        cat_emb_size: int = Config.CAT_EMB_SIZE,
        dose_mlp_hid: int = Config.DOSE_MLP_HID,
        resp_mlp_hid: int = Config.RESP_MLP_HID,
        num_layers: int = Config.NUM_LAYERS,
        num_heads: int = Config.NUM_HEADS,
        dropout: float = Config.DROPOUT
    ):
        """
        Initialize the model.
        
        Args:
            vocabs: Vocabulary dictionaries for categorical features
            hidden_size: Hidden dimension size
            cat_emb_size: Categorical embedding size
            dose_mlp_hid: Dose MLP hidden size
            resp_mlp_hid: Response MLP hidden size
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            dropout: Dropout rate
        """
        super().__init__()
        self.hidden_size = hidden_size
        proto_emb_size = getattr(Config, "ASSAY_PROTOCOL_EMB_SIZE", None) or cat_emb_size
        n_layers = getattr(Config, "ASSAY_NUM_LAYERS", None) or num_layers
        dr_mlp_hid = getattr(Config, "ASSAY_DR_MLP_HID", None) or dose_mlp_hid
        resp_mlp_hid_use = getattr(Config, "ASSAY_DR_MLP_HID", None) or resp_mlp_hid

        # Categorical embeddings (protocol can use larger embedding when ASSAY_PROTOCOL_EMB_SIZE is set)
        self.proto_emb = nn.Embedding(len(vocabs['Protocol_name']), proto_emb_size)
        self.cat_emb = nn.Embedding(len(vocabs['Target_category']), cat_emb_size)
        self.ctype_emb = nn.Embedding(len(vocabs['Cell_type']), cat_emb_size)
        self.mode_emb = nn.Embedding(len(vocabs['Mode']), cat_emb_size)
        self.tech_emb = nn.Embedding(len(vocabs['Technology']), cat_emb_size)
        self.sdt_emb = nn.Embedding(len(vocabs['is_ratio']), cat_emb_size)

        # Projection layers
        self.proto_proj = nn.Linear(proto_emb_size, hidden_size)
        self.cat_proj = nn.Linear(cat_emb_size, hidden_size)
        self.ctype_proj = nn.Linear(cat_emb_size, hidden_size)
        self.mode_proj = nn.Linear(cat_emb_size, hidden_size)
        self.tech_proj = nn.Linear(cat_emb_size, hidden_size)
        self.sdt_proj = nn.Linear(cat_emb_size, hidden_size)
        
        # Dose and response encoders (wider when ASSAY_DR_MLP_HID set for stronger dr_tokens)
        self.dose_mlp = nn.Sequential(
            nn.Linear(1, dr_mlp_hid),
            nn.ReLU(),
            nn.Linear(dr_mlp_hid, hidden_size),
        )
        self.resp_mlp = nn.Sequential(
            nn.Linear(1, resp_mlp_hid_use),
            nn.ReLU(),
            nn.Linear(resp_mlp_hid_use, hidden_size),
        )
        
        # Special tokens and normalization
        self.cls_base = nn.Parameter(torch.randn(hidden_size) * 0.02)
        self.mask_resp_emb = nn.Parameter(torch.randn(hidden_size) * 0.02)
        self.cls_ln = nn.LayerNorm(hidden_size)
        self.token_ln = nn.LayerNorm(hidden_size)
        self.zero_dr_assay_ctx: bool = bool(getattr(Config, "ASSAY_ZERO_DR_ASSAY_CTX", False))

        # Optional: learned position embeddings for [CLS + 15 dose positions] (seq length 16)
        self.use_position_emb = getattr(Config, "ASSAY_USE_POSITION_EMB", False)
        if self.use_position_emb:
            self.pos_emb = nn.Parameter(torch.randn(1, 16, hidden_size) * 0.02)

        # Transformer encoder (pre-norm and GELU optional for better training)
        dim_ff = getattr(Config, "ASSAY_DIM_FEEDFORWARD", None) or (4 * hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=dim_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=getattr(Config, "ASSAY_NORM_FIRST", False),
            activation=getattr(Config, "ASSAY_ACTIVATION", "relu"),
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        
        # Prediction heads
        self.pred_head = nn.Linear(hidden_size, 1)  # Response prediction
        self.head_curve_class2 = nn.Linear(hidden_size, 1)  # Curve class
        self.head_ac50 = nn.Linear(hidden_size, 1)  # AC50 prediction
        
        # Assay outcome classification (CLS head). Always 4-class collapsed: inactive, agonist, antagonist, cytotoxic.
        if "Assay_outcome" in vocabs:
            self.num_outcome_classes = len(vocabs["Assay_outcome"])
            self.head_outcome = nn.Linear(hidden_size, self.num_outcome_classes)
        else:
            self.num_outcome_classes = 0
            self.head_outcome = None
        self.head_mech_probe = nn.Linear(hidden_size, 3)      # agonist, antagonist, inactive
        self.head_nonmech_probe = nn.Linear(hidden_size, 2)   # active, inactive
        # Optional: outcome and AC50 heads from mean-pool(dr_tokens) so dr_tokens get outcome/AC50 gradient
        self._dr_outcome_weight = getattr(Config, "ASSAY_DR_OUTCOME_WEIGHT", 0.0)
        self._dr_ac50_weight = getattr(Config, "ASSAY_DR_AC50_WEIGHT", 0.0)
        if "Assay_outcome" in vocabs and self._dr_outcome_weight > 0:
            self.head_outcome_dr = nn.Linear(hidden_size, self.num_outcome_classes)
        else:
            self.head_outcome_dr = None
        if self._dr_ac50_weight > 0:
            self.head_ac50_dr = nn.Linear(hidden_size, 1)
        else:
            self.head_ac50_dr = None
    
    def forward(
        self,
        cat_idxs: torch.Tensor,
        log_dose: torch.Tensor,
        resp_norm: torch.Tensor,
        resp_valid_mask: torch.Tensor,
        mask_positions: torch.Tensor,
        return_aux: bool = False,
        smiles_list: Optional[List[str]] = None,
    ) -> Tuple[torch.Tensor, ...]:
        """
        Forward pass.
        
        Args:
            cat_idxs: Categorical indices (B, 6)
            log_dose: Log10 doses (B, 15)
            resp_norm: Normalized responses (B, 15)
            resp_valid_mask: Valid response mask (B, 15)
            mask_positions: Positions to mask (B, 15)
            return_aux: Whether to return auxiliary outputs
            smiles_list: Ignored (optional for API compatibility with callers that still pass SMILES).

        Returns:
            Predictions and optionally auxiliary outputs
        """
        B = cat_idxs.size(0)
        device = cat_idxs.device
        
        # Extract categorical indices
        proto_idx, cat_idx, ctype_idx, mode_idx, tech_idx, sdt_idx = cat_idxs.T
        
        # Categorical embeddings
        v_proto = self.proto_proj(self.proto_emb(proto_idx))
        v_cat = self.cat_proj(self.cat_emb(cat_idx))
        v_ctype = self.ctype_proj(self.ctype_emb(ctype_idx))
        v_mode = self.mode_proj(self.mode_emb(mode_idx))
        v_tech = self.tech_proj(self.tech_emb(tech_idx))
        v_sdt = self.sdt_proj(self.sdt_emb(sdt_idx))
        
        assay_ctx = v_proto + v_cat + v_ctype + v_mode + v_tech + v_sdt
        
        # CLS token
        cls_base = self.cls_base.unsqueeze(0).expand(B, -1)
        cls_tok = self.cls_ln(cls_base + assay_ctx)
        
        # Dose and response embeddings
        dose_emb = self.dose_mlp(log_dose.unsqueeze(-1))
        resp_emb = self.resp_mlp(resp_norm.unsqueeze(-1))
        
        # Apply masking
        mask_vec = self.mask_resp_emb.view(1, 1, -1)
        resp_emb = torch.where(mask_positions.unsqueeze(-1), mask_vec, resp_emb)
        
        # DR tokens: normal path adds assay_ctx to every position; ablation uses dose+response only.
        if self.zero_dr_assay_ctx:
            token_emb = self.token_ln(dose_emb + resp_emb)
        else:
            assay_ctx_tokens = assay_ctx.unsqueeze(1).expand(-1, 15, -1)
            token_emb = self.token_ln(assay_ctx_tokens + dose_emb + resp_emb)
        
        # Concatenate CLS and tokens
        seq = torch.cat([cls_tok.unsqueeze(1), token_emb], dim=1)
        if self.use_position_emb:
            seq = seq + self.pos_emb.to(device)

        # Transformer encoding
        enc_out = self.encoder(seq)
        cls_encoder = enc_out[:, 0, :]
        tok_out = enc_out[:, 1:, :]
        cls_out = cls_encoder

        # Predictions
        pred = self.pred_head(tok_out).squeeze(-1)

        if return_aux:
            curve_class2_pred = self.head_curve_class2(cls_out).squeeze(-1)
            assay_out_logits = self.head_outcome(cls_out) if self.head_outcome else None
            # Mean-pool dr_tokens over valid dose positions; optional outcome and AC50 heads so dr_tokens get outcome/AC50 gradient
            assay_out_logits_dr = None
            ac50_pred_dr = None
            if self.head_outcome_dr is not None or self.head_ac50_dr is not None:
                mask_exp = resp_valid_mask.unsqueeze(-1).float()
                sum_emb = (tok_out * mask_exp).sum(dim=1)
                cnt = resp_valid_mask.sum(dim=1, keepdim=True).clamp(min=1e-9).float()
                dr_pool = sum_emb / cnt
                if self.head_outcome_dr is not None:
                    assay_out_logits_dr = self.head_outcome_dr(dr_pool)
                if self.head_ac50_dr is not None:
                    ac50_pred_dr = self.head_ac50_dr(dr_pool).squeeze(-1)
            # Return 7-tuple when return_aux: (..., assay_out_logits, assay_out_logits_dr, ac50_pred_dr)
            return pred, cls_out, tok_out, curve_class2_pred, assay_out_logits, assay_out_logits_dr, ac50_pred_dr

        return pred, cls_out, tok_out

    def branch_probe_logits(self, cls_out: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Branch teacher heads on frozen backbone CLS output."""
        return self.head_mech_probe(cls_out), self.head_nonmech_probe(cls_out)


# ============================================================================
# Training Utilities
# ============================================================================

def make_mask_positions(
    valid_mask: torch.Tensor,
    mask_ratio: float = Config.MASK_RATIO
) -> torch.Tensor:
    """
    Create random mask positions for training.
    
    Args:
        valid_mask: Boolean tensor (B, 15) indicating valid positions
        mask_ratio: Fraction of valid positions to mask
        
    Returns:
        Boolean tensor (B, 15) indicating masked positions
    """
    B, N = valid_mask.shape
    mask_positions = torch.zeros_like(valid_mask, dtype=torch.bool)
    
    for b in range(B):
        valid_idx = torch.where(valid_mask[b])[0]
        n_valid = len(valid_idx)
        
        if n_valid == 0:
            continue
            
        n_mask = max(1, int(round(mask_ratio * n_valid)))
        idx_mask = valid_idx[torch.randperm(n_valid)[:n_mask]]
        mask_positions[b, idx_mask] = True
    
    return mask_positions


# ============================================================================
# Training Functions
# ============================================================================

def _apply_random_encoder_ablation(model: nn.Module) -> None:
    """Re-init every submodule that implements ``reset_parameters``, plus bare ``nn.Parameter`` members.

    ``nn.Module.modules()`` visits submodules (``nn.Linear``, ``nn.Embedding``, …) but skips bare
    ``nn.Parameter`` attributes on ``AssayTransformer`` — ``cls_base``, ``mask_resp_emb``, and
    optionally ``pos_emb``. Without the explicit re-init below those keep ``__init__`` draws and the
    random-encoder baseline is incomplete.
    """
    m = model.module if isinstance(model, nn.DataParallel) else model
    for mod in m.modules():
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
    with torch.no_grad():
        for attr in ("cls_base", "mask_resp_emb", "pos_emb"):
            if hasattr(m, attr):
                p = getattr(m, attr)
                if isinstance(p, nn.Parameter):
                    nn.init.normal_(p, mean=0.0, std=0.02)


def _shuffle_cat_idxs_across_batch(cat_idxs: torch.Tensor) -> torch.Tensor:
    """Permute rows of ``cat_idxs`` so assay embeddings do not match the dose--response row."""
    b = cat_idxs.size(0)
    if b <= 1:
        return cat_idxs
    perm = torch.randperm(b, device=cat_idxs.device)
    return cat_idxs[perm]


def _shuffle_resp_norm_within_curve(
    resp_norm: torch.Tensor,
    resp_valid_mask: torch.Tensor,
) -> torch.Tensor:
    """Shuffle normalized responses across dose slots within each row; dose order unchanged.

    Only positions where ``resp_valid_mask`` is true are permuted; invalid positions are
    copied unchanged. Rows with fewer than two valid points are unchanged. Use as a
    training-only ablation to break dose--response pairing while preserving the dose grid.
    """
    out = resp_norm.clone()
    bsz, _ = resp_norm.shape
    device = resp_norm.device
    for b in range(bsz):
        valid = torch.nonzero(resp_valid_mask[b], as_tuple=False).squeeze(-1)
        if valid.numel() <= 1:
            continue
        vals = resp_norm[b, valid].clone()
        perm = torch.randperm(valid.numel(), device=device)
        out[b, valid] = vals[perm]
    return out


def _swap_resp_across_batch(
    resp_norm: torch.Tensor,
    resp_valid_mask: torch.Tensor,
    log_dose: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Swap dose--response rows across the batch; ``cat_idxs`` and outcome labels stay row-aligned.

    Each row keeps its metadata and supervision targets while ``log_dose``, ``resp_norm``, and
    ``resp_valid_mask`` are permuted together — a null control: DR tokens no longer match that row's
    true outcome. Use in backbone/foundation training only; probes should use unswapped batches.
    """
    b = resp_norm.size(0)
    if b <= 1:
        return resp_norm, resp_valid_mask, log_dose
    perm = torch.randperm(b, device=resp_norm.device)
    return resp_norm[perm], resp_valid_mask[perm], log_dose[perm]


def train_and_validate(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    vocabs: Dict[str, Dict[str, int]],
    *,
    shuffle_assay_context: bool = False,
    swap_resp_across_batch: bool = False,
    shuffle_resp_curve_phase1: bool = False,
    zero_dr_assay_ctx: bool = False,
) -> None:
    """
    Train and validate the model.

    Args:
        model: Model to train
        train_loader: Training data loader
        val_loader: Validation data loader
        vocabs: Vocabulary dictionaries
        shuffle_assay_context: permute assay ``cat_idxs`` across the batch (training only).
        swap_resp_across_batch: permute ``resp_norm``/``log_dose``/``resp_valid_mask`` across
            batch rows; labels unchanged (training only).
        shuffle_resp_curve_phase1: shuffle ``resp_norm`` within each row (dose grid
            unchanged) for both training and validation. Outcome loss is kept active —
            labels describe compound biology, not curve shape. Tests whether curve shape
            (dose-response ordering) is necessary for learning useful representations.
        zero_dr_assay_ctx: mirrors ``main()`` / CLI for documentation; DR path is fixed on
            the module via ``Config.ASSAY_ZERO_DR_ASSAY_CTX``. Not forwarded.
    """
    _ = zero_dr_assay_ctx  # API parity with main()/CLI; effective setting is Config + frozen model.
    model = model.to(Config.DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Config.LR,
        weight_decay=Config.WEIGHT_DECAY
    )

    mse_loss = nn.MSELoss(reduction="mean")

    # Class weights for 4-class collapsed outcomes (inactive, agonist, antagonist, cytotoxic)
    ao_vocab = vocabs["Assay_outcome"]
    num_out_classes = len(ao_vocab)
    class_weights = torch.ones(num_out_classes, dtype=torch.float32)
    if "agonist" in ao_vocab:
        class_weights[ao_vocab["agonist"]] = Config.AGONIST_WEIGHT
    if "antagonist" in ao_vocab:
        class_weights[ao_vocab["antagonist"]] = Config.ANTAGONIST_WEIGHT
    class_weights = class_weights.to(Config.DEVICE)
    outcome_loss_fn = FocalLoss(alpha=class_weights, gamma=Config.FOCAL_GAMMA)

    # Prepare logging
    Config.MODEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _write_log_header()

    best_val_mse = float("inf")
    best_epoch = -1

    for epoch in range(1, Config.EPOCHS + 1):
        train_mse = _train_epoch(
            model,
            train_loader,
            optimizer,
            mse_loss,
            outcome_loss_fn,
            epoch,
            shuffle_assay_context=shuffle_assay_context,
            swap_resp_across_batch=swap_resp_across_batch,
            shuffle_resp_curve_phase1=shuffle_resp_curve_phase1,
        )

        val_results = _validate_epoch(
            model, val_loader, vocabs, mse_loss,
            shuffle_resp_curve_phase1=shuffle_resp_curve_phase1,
        )

        logging.info(
            f"Epoch {epoch} - "
            f"val masked MSE: {val_results['val_mse']:.4f}, "
            f"Outcome acc: {val_results['outcome_acc']:.4f}"
        )

        if val_results['val_mse'] < best_val_mse:
            best_val_mse = val_results['val_mse']
            best_epoch = epoch
            _save_model(model, Config.BEST_MODEL_PATH)
            logging.info(f"  → New best model at epoch {epoch}")

        _write_log_entry(epoch, train_mse, val_results)

    _save_model(model, Config.LAST_MODEL_PATH)
    logging.info(f"Training finished. Best val MSE at epoch {best_epoch}: {best_val_mse:.4f}")


def _train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    mse_loss: nn.Module,
    outcome_loss_fn: nn.Module,
    epoch: int,
    *,
    shuffle_assay_context: bool = False,
    swap_resp_across_batch: bool = False,
    shuffle_resp_curve_phase1: bool = False,
) -> float:
    """Train for one epoch.

    Losses:
      1. masked_loss = MSE(pred[mask], resp_norm_target[mask]). ``resp_norm_target`` is the original
         curve (before swap / within-row permutation). The forward sees the corrupted ``resp_norm``;
         the objective is to reconstruct the true per-dose curve from possibly corrupted inputs.
      2. outcome_loss on collapsed 4-class (inactive, agonist, antagonist, cytotoxic); unknown (-1) ignored.
         Kept active even when ``shuffle_resp_curve_phase1`` is on — the outcome label describes
         the compound's biology and is valid regardless of input dose ordering.
      3. loss = masked_loss + LAMBDA * outcome_loss
      4. ASSAY_DR_OUTCOME_WEIGHT: add outcome loss from mean-pool(dr_tokens) when > 0.
      5. ASSAY_DR_AC50_WEIGHT: add AC50 regression loss from mean-pool(dr_tokens) when > 0.
    Dataset may include broader floor |Curve_class2| in {1,2,3,4}; supervised outcome-style losses use the
    stricter ALLOWED_CURVE_CLASS2_FOR_AGG mask.
    """
    model.train()
    total_loss = 0.0
    total_masked = 0

    for step, batch in enumerate(train_loader, start=1):
        cat_idxs = batch["cat_idxs"].to(Config.DEVICE)
        if shuffle_assay_context:
            cat_idxs = _shuffle_cat_idxs_across_batch(cat_idxs)
        log_dose = batch["log_dose"].to(Config.DEVICE)
        resp_norm = batch["resp_norm"].to(Config.DEVICE)
        resp_valid_mask = batch["resp_valid_mask"].to(Config.DEVICE)
        assay_outcome_true = batch["assay_outcome_idx"].to(Config.DEVICE)
        ac50_log = batch["ac50_log"].to(Config.DEVICE)
        curve_class2_true = batch["curve_class2"].to(Config.DEVICE)

        if swap_resp_across_batch:
            resp_norm_target = resp_norm.clone()
            resp_valid_mask_target = resp_valid_mask.clone()
            resp_norm, resp_valid_mask, log_dose = _swap_resp_across_batch(
                resp_norm, resp_valid_mask, log_dose
            )
        else:
            resp_norm_target = resp_norm
            resp_valid_mask_target = resp_valid_mask

        if shuffle_resp_curve_phase1:
            # Shuffle resp_norm within each row (dose grid unchanged); resp_norm_target
            # remains the original ordered curve so masked MSE still reconstructs true values.
            resp_norm = _shuffle_resp_norm_within_curve(resp_norm, resp_valid_mask)

        mask_positions = make_mask_positions(resp_valid_mask_target)
        mask = mask_positions & resp_valid_mask_target

        if not mask.any():
            continue

        allowed_cc2 = ALLOWED_CURVE_CLASS2_FOR_AGG
        cc2_vals = curve_class2_true.cpu().tolist()
        cc2_allowed = torch.tensor(
            [float(x) in allowed_cc2 for x in cc2_vals],
            device=Config.DEVICE,
            dtype=torch.bool,
        )

        optimizer.zero_grad()
        pred, cls_out, _, _, assay_out_logits, assay_out_logits_dr, ac50_pred_dr = model(
            cat_idxs, log_dose, resp_norm, resp_valid_mask,
            mask_positions, return_aux=True,
            smiles_list=batch["SMILES"],
        )

        masked_loss = mse_loss(pred[mask], resp_norm_target[mask])

        outcome_labels = assay_outcome_true
        valid_outcome = (assay_outcome_true >= 0) & cc2_allowed

        if valid_outcome.any():
            outcome_loss = outcome_loss_fn(
                assay_out_logits[valid_outcome],
                outcome_labels[valid_outcome]
            )
        else:
            outcome_loss = 0.0

        loss = masked_loss + Config.LAMBDA * outcome_loss

        dr_outcome_weight = getattr(Config, "ASSAY_DR_OUTCOME_WEIGHT", 0.0)
        if dr_outcome_weight > 0 and assay_out_logits_dr is not None and valid_outcome.any():
            loss = loss + dr_outcome_weight * outcome_loss_fn(
                assay_out_logits_dr[valid_outcome],
                outcome_labels[valid_outcome]
            )
        dr_ac50_weight = getattr(Config, "ASSAY_DR_AC50_WEIGHT", 0.0)
        if dr_ac50_weight > 0 and ac50_pred_dr is not None:
            valid_ac50 = ~torch.isnan(ac50_log) & cc2_allowed
            if valid_ac50.any():
                loss = loss + dr_ac50_weight * mse_loss(ac50_pred_dr[valid_ac50], ac50_log[valid_ac50])

        loss.backward()
        optimizer.step()

        n_mask = mask.sum().item()
        total_loss += masked_loss.item() * n_mask
        total_masked += n_mask

        if step % 1000 == 0 or step == 1:
            logging.info(f"Epoch {epoch}/{Config.EPOCHS} | "
                         f"Batch {step}/{len(train_loader)} | "
                         f"Loss {loss.item():.4f}")

    return total_loss / max(1, total_masked)


def _validate_epoch(
    model: nn.Module,
    val_loader: DataLoader,
    vocabs: Dict[str, Dict[str, int]],
    mse_loss: nn.Module,
    *,
    shuffle_resp_curve_phase1: bool = False,
) -> Dict[str, float]:
    """Validate for one epoch. Outcome accuracy is 4-class collapsed (unknown excluded).

    When ``shuffle_resp_curve_phase1`` is True, ``resp_norm`` is shuffled within each
    row before the forward pass so val MSE reflects the same input distribution as training.
    """
    model.eval()

    total_loss = 0.0
    total_masked = 0
    outcome_correct = 0
    outcome_total = 0

    with torch.no_grad():
        for batch in val_loader:
            cat_idxs = batch["cat_idxs"].to(Config.DEVICE)
            log_dose = batch["log_dose"].to(Config.DEVICE)
            resp_norm = batch["resp_norm"].to(Config.DEVICE)
            resp_valid_mask = batch["resp_valid_mask"].to(Config.DEVICE)
            assay_outcome_true = batch["assay_outcome_idx"].to(Config.DEVICE)
            curve_class2_true = batch["curve_class2"].to(Config.DEVICE)

            if shuffle_resp_curve_phase1:
                resp_norm = _shuffle_resp_norm_within_curve(resp_norm, resp_valid_mask)

            mask_positions = make_mask_positions(resp_valid_mask)
            mask = mask_positions & resp_valid_mask

            if not mask.any():
                continue

            pred, cls_out, _, _, assay_out_logits, _, _ = model(
                cat_idxs, log_dose, resp_norm, resp_valid_mask,
                mask_positions, return_aux=True,
                smiles_list=batch["SMILES"],
            )

            loss = mse_loss(pred[mask], resp_norm[mask])
            n_mask = mask.sum().item()
            total_loss += loss.item() * n_mask
            total_masked += n_mask

            pred_labels = assay_out_logits.argmax(dim=-1)
            allowed_cc2 = ALLOWED_CURVE_CLASS2_FOR_AGG
            cc2_vals = curve_class2_true.cpu().tolist()
            cc2_allowed = torch.tensor(
                [float(x) in allowed_cc2 for x in cc2_vals],
                device=Config.DEVICE,
                dtype=torch.bool,
            )
            valid_outcome = (assay_outcome_true >= 0) & cc2_allowed
            if valid_outcome.any():
                outcome_correct += (pred_labels[valid_outcome] == assay_outcome_true[valid_outcome]).sum().item()
                outcome_total += valid_outcome.sum().item()

    return {
        'val_mse': total_loss / max(1, total_masked),
        'outcome_acc': outcome_correct / max(1, outcome_total),
    }


def collapse_outcome(outcome_str: str) -> str:
    """Collapse the eight Assay outcomes into five: agonist, antagonist, cytotoxic, inactive, unknown.

    Eight inputs: active agonist, active antagonist, inactive, inconclusive,
    inconclusive agonist, inconclusive agonist (cytotoxic), inconclusive antagonist,
    inconclusive antagonist (cytotoxic).

    Returns one of: 'agonist', 'antagonist', 'cytotoxic', 'inactive', 'unknown'.
    'inconclusive' (bare) is mapped to 'unknown'. Unknown is ignored in training.

    Kept identical to ``tox21_mc_protocol_runtime.collapse_outcome`` and
    to ``config.OUTCOME_CANONICAL_ORDER`` / ``head_outcome`` indices (0–3) used by branch-label helpers
    (``add_branch_labels`` in ``mc_ensemble_branch_meanpoolStudent_noddp``) and ``backbone_outcome_logits_cache``.
    """
    if pd.isna(outcome_str):
        return "unknown"
    s = outcome_str.strip().lower()
    if s == "inactive":
        return "inactive"
    if "cytotoxic" in s:
        return "cytotoxic"
    if s == "inconclusive":
        return "unknown"
    if "agonist" in s and "antagonist" not in s:
        return "agonist"
    if "antagonist" in s:
        return "antagonist"
    return "unknown"


def get_outcome_aggregation_mode() -> str:
    """Prefer ProtocolConfig.OUTCOME_AGGREGATION_MODE (ensemble) when importable; else Config."""
    m = getattr(Config, "OUTCOME_AGGREGATION_MODE", "plurality")
    try:
        from config import ProtocolConfig as _PC  # type: ignore
        m = getattr(_PC, "OUTCOME_AGGREGATION_MODE", m)
    except ImportError:
        pass
    return str(m).strip().lower()


def _plurality_four_classes(usable: List[str]) -> str:
    outcome_list = ["inactive", "agonist", "antagonist", "cytotoxic"]
    counts = {outcome: usable.count(outcome) for outcome in outcome_list}
    max_c = max(counts.values())
    if max_c <= 0:
        return "unknown"
    winners = [o for o, c in counts.items() if c == max_c]
    if len(winners) == 1:
        return winners[0]
    return "unknown"


def _plurality_active_classes_only(usable: List[str]) -> str:
    """Plurality over agonist / antagonist / cytotoxic; inactive entries in usable are ignored."""
    act = ["agonist", "antagonist", "cytotoxic"]
    counts = {outcome: usable.count(outcome) for outcome in act}
    max_c = max(counts.values())
    if max_c <= 0:
        return "unknown"
    winners = [o for o, c in counts.items() if c == max_c]
    if len(winners) == 1:
        return winners[0]
    return "unknown"


def resolve_aggregated_outcome_from_collapsed(collapsed: List[str], mode: Optional[str] = None) -> str:
    """
    Curve-level label from replicate-level collapsed outcomes.

    ``collapsed`` must include **every** replicate (agonist / antagonist / cytotoxic / inactive / unknown).
    Consensus rules compare active vs inactive vs unknown counts on this full list so that e.g.
    [agonist, unknown, unknown, unknown] does not become agonist.

    Modes:
      - plurality: vote across inactive + three actives on replicates that are not ``unknown``.
      - consensus_inactive_ignore_inactive_for_active: all inactive -> inactive; require
        n_active > n_unknown; else unique plurality among active classes only (inactive ignored for that vote).
      - consensus_active_majority_clear_active: all inactive -> inactive; require n_active > n_inactive and
        n_active > n_unknown; then unique plurality among active classes only.
    """
    if not collapsed:
        return "unknown"
    mode = (mode or get_outcome_aggregation_mode()).strip().lower()
    act = ("agonist", "antagonist", "cytotoxic")

    if mode == "plurality":
        non_unk = [c for c in collapsed if c != "unknown"]
        if not non_unk:
            return "unknown"
        return _plurality_four_classes(non_unk)

    if mode == "consensus_inactive_ignore_inactive_for_active":
        if all(c == "inactive" for c in collapsed):
            return "inactive"
        n_active = sum(1 for c in collapsed if c in act)
        n_unknown = sum(1 for c in collapsed if c == "unknown")
        if n_active <= n_unknown:
            return "unknown"
        active_only = [c for c in collapsed if c in act]
        return _plurality_active_classes_only(active_only)

    if mode == "consensus_active_majority_clear_active":
        if all(c == "inactive" for c in collapsed):
            return "inactive"
        n_inactive = sum(1 for c in collapsed if c == "inactive")
        n_active = sum(1 for c in collapsed if c in act)
        n_unknown = sum(1 for c in collapsed if c == "unknown")
        if n_active <= n_inactive:
            return "unknown"
        if n_active <= n_unknown:
            return "unknown"
        active_only = [c for c in collapsed if c in act]
        return _plurality_active_classes_only(active_only)

    logging.warning("Unknown OUTCOME_AGGREGATION_MODE=%r; using plurality.", mode)
    non_unk = [c for c in collapsed if c != "unknown"]
    return _plurality_four_classes(non_unk) if non_unk else "unknown"


def replicate_mask_for_curve_aggregation(
    collapsed_per_replicate: List[str],
    final_outcome: str,
    mode: Optional[str] = None,
) -> np.ndarray:
    """
    Boolean mask: which replicates to include when mean-pooling dose-response, AC50, CLS, dr_tokens, logits.

    For consensus_inactive_ignore_inactive_for_active and consensus_active_majority_clear_active: if final
    is an active class, only replicates whose collapsed label equals that class; if inactive, only inactive;
    if unknown, all True. Plurality mode: all True.
    """
    n = len(collapsed_per_replicate)
    mode = (mode or get_outcome_aggregation_mode()).strip().lower()
    if mode == "plurality":
        return np.ones(n, dtype=bool)

    if mode in ("consensus_inactive_ignore_inactive_for_active", "consensus_active_majority_clear_active"):
        if final_outcome == "unknown":
            return np.ones(n, dtype=bool)
        if final_outcome == "inactive":
            return np.array([c == "inactive" for c in collapsed_per_replicate], dtype=bool)
        return np.array([c == final_outcome for c in collapsed_per_replicate], dtype=bool)

    return np.ones(n, dtype=bool)


def _save_model(model: nn.Module, path: Path) -> None:
    """Save model state dict."""
    state_dict = (
        model.module.state_dict()
        if isinstance(model, nn.DataParallel)
        else model.state_dict()
    )
    torch.save(state_dict, path)


def _wrap_assay_model(base_model: nn.Module) -> nn.Module:
    """Wrap backbone in ``DataParallel`` when multiple CUDA devices are visible."""
    return nn.DataParallel(base_model).to(Config.DEVICE)


def configure_assay_backbone_from_checkpoint_state(state: Any) -> None:
    """No-op kept for callers.

    Legacy checkpoints may contain ``chemberta.*`` / ``chem_dr_fusion.*`` keys; those modules are no
    longer part of ``AssayTransformer``. Use ``load_state_dict(..., strict=False)`` to load backbone weights.
    """
    return


def _write_log_header() -> None:
    """Write CSV log file header."""
    with open(Config.LOG_PATH, "w") as f:
        f.write(
            f"# Hyperparameters\n"
            f"# hidden_size: {Config.HIDDEN_SIZE}\n"
            f"# cat_emb_size: {Config.CAT_EMB_SIZE}\n"
            f"# batch_size: {Config.BATCH_SIZE}\n"
            f"# epochs: {Config.EPOCHS}\n"
            f"# lr: {Config.LR}\n"
            f"# seed: {Config.SEED}\n"
            f"epoch,train_masked_mse,val_masked_mse,outcome_acc\n"
        )


def _write_log_entry(epoch: int, train_mse: float, val_results: Dict) -> None:
    """Write a log entry."""
    with open(Config.LOG_PATH, "a") as f:
        f.write(
            f"{epoch},{train_mse:.4f},{val_results['val_mse']:.4f},"
            f"{val_results['outcome_acc']:.4f}\n"
        )


# ============================================================================
# Probe Training Functions
# ============================================================================

def train_outcome_probe(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    vocabs: Dict[str, Dict[str, int]],
    epochs: int = Config.EPOCHS_PROBE,
    *,
    shuffle_resp_within_curve: bool = False,
) -> None:
    """Train branch probe heads on frozen backbone and save a probed checkpoint.

    When ``shuffle_resp_within_curve=True``, ``resp_norm`` is shuffled within each row
    during both training and validation. Use to test whether probe heads trained on a
    consistent shuffled-curve distribution can classify outcome — isolating whether the
    probe itself needs curve shape, given the backbone's representations. Separate output
    paths are used so clean probe results are not overwritten.
    """
    model.to(Config.DEVICE)

    backbone = model.module if isinstance(model, nn.DataParallel) else model
    for name, param in backbone.named_parameters():
        param.requires_grad = ("head_mech_probe" in name) or ("head_nonmech_probe" in name)

    optimizer = torch.optim.AdamW(
        [p for p in backbone.parameters() if p.requires_grad],
        lr=1e-3,
        weight_decay=1e-4
    )
    mech_weights = torch.tensor(
        [Config.AGONIST_WEIGHT, Config.ANTAGONIST_WEIGHT, 1.0],
        dtype=torch.float32,
        device=Config.DEVICE,
    )
    mech_loss_fn = FocalLoss(alpha=mech_weights, gamma=Config.FOCAL_GAMMA)
    nonmech_loss_fn = nn.CrossEntropyLoss()

    if shuffle_resp_within_curve:
        probe_path = Config.MODEL_OUTPUT_DIR / "probe_shuffled_within_row.csv"
        report_path = Config.MODEL_OUTPUT_DIR / "branch_probe_val_shuffled_within_row.txt"
        probed_model_path = Config.MODEL_OUTPUT_DIR / "assay_backbone_best_probed_shuffled.pt"
        label = "SHUFFLED WITHIN-ROW"
    else:
        probe_path = Config.PROBE_PATH
        report_path = Config.REPORT_PATH
        probed_model_path = Config.PROBED_MODEL_PATH
        label = "CLEAN"

    probe_path.parent.mkdir(parents=True, exist_ok=True)
    with open(probe_path, "w") as f:
        f.write("epoch,val_mech_f1_macro,val_nonmech_f1_binary,val_score\n")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write(f"Branch probe — VALIDATION SET ({label} DR)\n\n")

    best_score = -1.0
    for epoch in range(1, epochs + 1):
        train_loss = _train_probe_epoch(
            model,
            train_loader,
            optimizer,
            mech_loss_fn,
            nonmech_loss_fn,
            shuffle_resp_within_curve=shuffle_resp_within_curve,
        )
        logging.info(f"[Probe Epoch {epoch}] Train CE loss: {train_loss:.4f}")

        metrics = _evaluate_probe(
            model, val_loader, vocabs,
            shuffle_resp_within_curve=shuffle_resp_within_curve,
        )
        logging.info(
            "Branch probe (%s) - mech F1 macro: %.4f, nonmech F1 binary: %.4f, score: %.4f",
            label,
            metrics["mech_f1_macro"],
            metrics["nonmech_f1_binary"],
            metrics["score"],
        )
        outcome_report = [
            f"\nEpoch: {epoch}\n",
            f"Mechanism macro-F1: {metrics['mech_f1_macro']:.4f}\n",
            f"Non-mechanism binary-F1: {metrics['nonmech_f1_binary']:.4f}\n",
            "\nMechanism branch report:\n",
            metrics["mech_report"],
            "\nNon-mechanism branch report:\n",
            metrics["nonmech_report"],
            "\n",
        ]
        with open(report_path, "a") as f:
            for s in outcome_report:
                f.write(s)

        with open(probe_path, "a") as f:
            f.write(
                f"{epoch},{metrics['mech_f1_macro']:.4f},"
                f"{metrics['nonmech_f1_binary']:.4f},"
                f"{metrics['score']:.4f}\n"
            )
        if metrics["score"] > best_score:
            best_score = metrics["score"]
            _save_model(model, probed_model_path)
            logging.info("  → New best probed branch teacher at epoch %s", epoch)


def _train_probe_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    mech_loss_fn: nn.Module,
    nonmech_loss_fn: nn.Module,
    *,
    shuffle_resp_within_curve: bool = False,
) -> float:
    """Train branch probe heads for one epoch on frozen backbone CLS outputs."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for batch in train_loader:
        cat_idxs = batch["cat_idxs"].to(Config.DEVICE)
        log_dose = batch["log_dose"].to(Config.DEVICE)
        resp_norm = batch["resp_norm"].to(Config.DEVICE)
        resp_valid_mask = batch["resp_valid_mask"].to(Config.DEVICE)
        branch_is_mech = batch["branch_is_mech"].to(Config.DEVICE)
        mech3_label = batch["mech3_label"].to(Config.DEVICE)
        nonmech2_label = batch["nonmech2_label"].to(Config.DEVICE)

        mask_mech = (branch_is_mech == 1) & (mech3_label >= 0)
        mask_non = (branch_is_mech == 0) & (nonmech2_label >= 0)
        if not (mask_mech.any() or mask_non.any()):
            continue

        if shuffle_resp_within_curve:
            resp_norm = _shuffle_resp_norm_within_curve(resp_norm, resp_valid_mask)

        mask_positions = torch.zeros_like(resp_valid_mask, dtype=torch.bool)
        optimizer.zero_grad()
        _, cls_out, _, _, _, _, _ = model(
            cat_idxs, log_dose, resp_norm, resp_valid_mask,
            mask_positions, return_aux=True,
            smiles_list=batch["SMILES"],
        )
        backbone = model.module if isinstance(model, nn.DataParallel) else model
        mech_logits, non_logits = backbone.branch_probe_logits(cls_out)
        loss = torch.tensor(0.0, device=Config.DEVICE)
        n_used = 0
        if mask_mech.any():
            loss = loss + mech_loss_fn(mech_logits[mask_mech], mech3_label[mask_mech])
            n_used += int(mask_mech.sum().item())
        if mask_non.any():
            loss = loss + nonmech_loss_fn(non_logits[mask_non], nonmech2_label[mask_non])
            n_used += int(mask_non.sum().item())

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * n_used
        total_samples += n_used

    return total_loss / max(1, total_samples)


def _evaluate_probe(
    model: nn.Module,
    data_loader: DataLoader,
    vocabs: Dict[str, Dict[str, int]],
    *,
    shuffle_resp_within_curve: bool = False,
) -> Dict[str, Any]:
    """Evaluate branch teacher heads on a dataset.

    Args:
        shuffle_resp_within_curve: if True, shuffle ``resp_norm`` across valid dose slots
            within each row before the forward pass. Used only for the test-time
            curve-shape ablation in ``evaluate_outcome_probe``; training and validation
            always use clean curves.

    Returns metrics including per-class precision/recall/F1 (via classification_report),
    per-class PR-AUC and ROC-AUC (one-vs-rest for the 3-class mech head; binary for the
    2-class nonmech head), and the raw confusion matrices for both branches. Probabilities
    are computed via softmax over the logits.
    """
    model.eval()
    mech_true, mech_pred = [], []
    non_true, non_pred = [], []
    mech_proba: List[np.ndarray] = []
    non_proba: List[np.ndarray] = []

    with torch.no_grad():
        for batch in data_loader:
            cat_idxs = batch["cat_idxs"].to(Config.DEVICE)
            log_dose = batch["log_dose"].to(Config.DEVICE)
            resp_norm = batch["resp_norm"].to(Config.DEVICE)
            resp_valid_mask = batch["resp_valid_mask"].to(Config.DEVICE)
            branch_is_mech = batch["branch_is_mech"].to(Config.DEVICE)
            mech3_label = batch["mech3_label"].to(Config.DEVICE)
            nonmech2_label = batch["nonmech2_label"].to(Config.DEVICE)

            if shuffle_resp_within_curve:
                resp_norm = _shuffle_resp_norm_within_curve(resp_norm, resp_valid_mask)

            mask_positions = torch.zeros_like(resp_valid_mask, dtype=torch.bool)
            _, cls_out, _, _, _, _, _ = model(
                cat_idxs, log_dose, resp_norm, resp_valid_mask,
                mask_positions, return_aux=True,
                smiles_list=batch["SMILES"],
            )
            backbone = model.module if isinstance(model, nn.DataParallel) else model
            mech_logits, non_logits = backbone.branch_probe_logits(cls_out)
            mech_softmax = torch.softmax(mech_logits, dim=-1)
            non_softmax = torch.softmax(non_logits, dim=-1)
            mp = mech_logits.argmax(dim=-1)
            npred = non_logits.argmax(dim=-1)
            mask_mech = (branch_is_mech == 1) & (mech3_label >= 0)
            mask_non = (branch_is_mech == 0) & (nonmech2_label >= 0)
            if mask_mech.any():
                mech_true.extend(mech3_label[mask_mech].cpu().numpy().tolist())
                mech_pred.extend(mp[mask_mech].cpu().numpy().tolist())
                mech_proba.append(mech_softmax[mask_mech].cpu().numpy())
            if mask_non.any():
                non_true.extend(nonmech2_label[mask_non].cpu().numpy().tolist())
                non_pred.extend(npred[mask_non].cpu().numpy().tolist())
                non_proba.append(non_softmax[mask_non].cpu().numpy())

    y_mech_true = np.array(mech_true)
    y_mech_pred = np.array(mech_pred)
    y_non_true = np.array(non_true)
    y_non_pred = np.array(non_pred)
    p_mech = np.concatenate(mech_proba, axis=0) if mech_proba else np.zeros((0, 3))
    p_non = np.concatenate(non_proba, axis=0) if non_proba else np.zeros((0, 2))
    mech_f1 = f1_score(y_mech_true, y_mech_pred, average="macro", zero_division=0) if len(y_mech_true) > 0 else 0.0
    non_f1 = f1_score(y_non_true, y_non_pred, average="binary", zero_division=0) if len(y_non_true) > 0 else 0.0

    # Per-class PR-AUC and ROC-AUC. Mech is 3-class one-vs-rest (labels 0,1,2 →
    # agonist, antagonist, inactive). Nonmech is binary on the active class
    # (label 0); we report the active-class score because "active" is the
    # minority and the metric of interest. AUC is undefined when only one class
    # is present in y_true; we report NaN in that edge case.
    mech_pr_auc: Dict[str, float] = {}
    mech_roc_auc: Dict[str, float] = {}
    if len(y_mech_true) > 0:
        for cls_idx, cls_name in enumerate(["agonist", "antagonist", "inactive"]):
            y_bin = (y_mech_true == cls_idx).astype(int)
            if y_bin.sum() > 0 and y_bin.sum() < len(y_bin):
                mech_pr_auc[cls_name] = float(average_precision_score(y_bin, p_mech[:, cls_idx]))
                mech_roc_auc[cls_name] = float(roc_auc_score(y_bin, p_mech[:, cls_idx]))
            else:
                mech_pr_auc[cls_name] = float("nan")
                mech_roc_auc[cls_name] = float("nan")
    non_pr_auc = float("nan")
    non_roc_auc = float("nan")
    if len(y_non_true) > 0:
        # active is label 0 (minority); compute AUC on its probability.
        y_active = (y_non_true == 0).astype(int)
        if y_active.sum() > 0 and y_active.sum() < len(y_active):
            non_pr_auc = float(average_precision_score(y_active, p_non[:, 0]))
            non_roc_auc = float(roc_auc_score(y_active, p_non[:, 0]))

    mech_cm = (
        confusion_matrix(y_mech_true, y_mech_pred, labels=[0, 1, 2]).tolist()
        if len(y_mech_true) > 0 else []
    )
    non_cm = (
        confusion_matrix(y_non_true, y_non_pred, labels=[0, 1]).tolist()
        if len(y_non_true) > 0 else []
    )

    return {
        "mech_f1_macro": mech_f1,
        "nonmech_f1_binary": non_f1,
        "score": 0.5 * (mech_f1 + non_f1),
        "mech_pr_auc": mech_pr_auc,           # {agonist, antagonist, inactive: float}
        "mech_roc_auc": mech_roc_auc,         # {agonist, antagonist, inactive: float}
        "nonmech_active_pr_auc": non_pr_auc,  # float (PR-AUC for the active class)
        "nonmech_active_roc_auc": non_roc_auc,
        "mech_confusion_matrix": mech_cm,     # rows=true, cols=pred; order [agonist, antagonist, inactive]
        "nonmech_confusion_matrix": non_cm,   # rows=true, cols=pred; order [active, inactive]
        "mech_n": int(len(y_mech_true)),
        "nonmech_n": int(len(y_non_true)),
        "mech_report": classification_report(
            y_mech_true, y_mech_pred,
            labels=[0, 1, 2],
            target_names=["agonist", "antagonist", "inactive"],
            digits=4,
            zero_division=0,
        ) if len(y_mech_true) > 0 else "(no mechanism rows)\n",
        "nonmech_report": classification_report(
            y_non_true, y_non_pred,
            labels=[0, 1],
            target_names=["active", "inactive"],
            digits=4,
            zero_division=0,
        ) if len(y_non_true) > 0 else "(no non-mechanism rows)\n",
    }


def evaluate_outcome_probe(
    model: nn.Module,
    test_loader: DataLoader,
    vocabs: Dict[str, Dict[str, int]],
    *,
    shuffle_resp_within_curve: bool = False,
    out_suffix: str = "",
) -> None:
    """Evaluate branch probe heads on test set.

    Args:
        shuffle_resp_within_curve: if True, shuffle ``resp_norm`` within each row before
            the forward pass. Results are written to a separate path so they do not
            overwrite the normal (clean) evaluation file.
        out_suffix: extra filename suffix to distinguish runs that would otherwise share
            the same output file (e.g. Phase 2b vs 2c — both use shuffled test).
            Inserted before the file extension, e.g. ``"_probe_clean"`` produces
            ``branch_probe_test_shuffled_within_row_probe_clean.txt``.
    """
    model.to(Config.DEVICE)
    model.eval()

    if shuffle_resp_within_curve:
        stem = f"branch_probe_test_shuffled_within_row{out_suffix}.txt"
        evaluate_path = Config.MODEL_OUTPUT_DIR / stem
    elif out_suffix:
        stem = f"{Config.EVALUATE_PATH.stem}{out_suffix}{Config.EVALUATE_PATH.suffix}"
        evaluate_path = Config.EVALUATE_PATH.with_name(stem)
    else:
        evaluate_path = Config.EVALUATE_PATH
    evaluate_path.parent.mkdir(parents=True, exist_ok=True)

    metrics = _evaluate_probe(
        model, test_loader, vocabs,
        shuffle_resp_within_curve=shuffle_resp_within_curve,
    )
    label = "SHUFFLED WITHIN-ROW" if shuffle_resp_within_curve else "CLEAN"

    logging.info("\nTest Set Evaluation (branch probe, %s DR)%s:", label, f" [{out_suffix.strip('_')}]" if out_suffix else "")
    logging.info(
        "Mechanism macro-F1: %.4f | Non-mechanism binary-F1: %.4f | score: %.4f",
        metrics["mech_f1_macro"],
        metrics["nonmech_f1_binary"],
        metrics["score"],
    )
    logging.info(
        "Per-class PR-AUC: agonist=%.4f antagonist=%.4f inactive=%.4f | "
        "nonmech-active PR-AUC=%.4f",
        metrics["mech_pr_auc"].get("agonist", float("nan")),
        metrics["mech_pr_auc"].get("antagonist", float("nan")),
        metrics["mech_pr_auc"].get("inactive", float("nan")),
        metrics["nonmech_active_pr_auc"],
    )

    with open(evaluate_path, "w") as f:
        header_extra = f" [{out_suffix.strip('_')}]" if out_suffix else ""
        f.write(f"Branch probe — TEST SET ({label} DR){header_extra}\n\n")
        f.write("mech_f1_macro,nonmech_f1_binary,score\n")
        f.write(
            f"{metrics['mech_f1_macro']:.4f},"
            f"{metrics['nonmech_f1_binary']:.4f},"
            f"{metrics['score']:.4f}\n\n"
        )
        f.write("Mechanism branch report:\n")
        f.write(metrics["mech_report"])
        f.write("\nNon-mechanism branch report:\n")
        f.write(metrics["nonmech_report"])

        # Per-class PR-AUC and ROC-AUC. Mech uses one-vs-rest for each of the
        # 3 classes; nonmech reports the active-class score (active is the
        # minority and the metric of interest for non-mechanism assays).
        f.write("\nPer-class PR-AUC and ROC-AUC:\n")
        f.write("class,pr_auc,roc_auc\n")
        for cls_name in ("agonist", "antagonist", "inactive"):
            pr = metrics["mech_pr_auc"].get(cls_name, float("nan"))
            roc = metrics["mech_roc_auc"].get(cls_name, float("nan"))
            f.write(f"mech_{cls_name},{pr:.4f},{roc:.4f}\n")
        f.write(
            f"nonmech_active,{metrics['nonmech_active_pr_auc']:.4f},"
            f"{metrics['nonmech_active_roc_auc']:.4f}\n"
        )

        # Confusion matrices (rows = true class, cols = predicted class).
        # Mech order: [agonist, antagonist, inactive]; nonmech order: [active, inactive].
        f.write("\nMechanism confusion matrix (rows=true, cols=pred; order: agonist, antagonist, inactive):\n")
        if metrics["mech_confusion_matrix"]:
            for row in metrics["mech_confusion_matrix"]:
                f.write(",".join(str(v) for v in row) + "\n")
        else:
            f.write("(no mechanism rows)\n")
        f.write("\nNon-mechanism confusion matrix (rows=true, cols=pred; order: active, inactive):\n")
        if metrics["nonmech_confusion_matrix"]:
            for row in metrics["nonmech_confusion_matrix"]:
                f.write(",".join(str(v) for v in row) + "\n")
        else:
            f.write("(no non-mechanism rows)\n")
    logging.info("Saved test eval to: %s", evaluate_path)


# ============================================================================
# AC50 Probe Training
# ============================================================================

def train_ac50_probe(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    epochs: int = Config.EPOCHS_PROBE,
) -> None:
    """
    Train AC50 regression probe on frozen backbone.
    Only uses samples with valid AC50 values (unpermuted DR batches).
    
    Args:
        model: Pre-trained model with AC50 head
        train_loader: Training data loader
        val_loader: Optional validation data loader
        epochs: Number of training epochs
    """
    model.to(Config.DEVICE)
    
    # Get the actual model (handle DataParallel)
    backbone = model.module if isinstance(model, nn.DataParallel) else model
    
    # Freeze backbone, train only AC50 head
    for name, param in backbone.named_parameters():
        param.requires_grad = "head_ac50" in name
    
    optimizer = torch.optim.AdamW(
        [p for p in backbone.parameters() if p.requires_grad],
        lr=1e-3,
        weight_decay=1e-4
    )
    criterion = nn.MSELoss()
    
    for epoch in range(1, epochs + 1):
        # Training
        model.train()
        total_loss = 0.0
        n_samples = 0
        
        for batch in train_loader:
            cat_idxs = batch["cat_idxs"].to(Config.DEVICE)
            log_dose = batch["log_dose"].to(Config.DEVICE)
            resp_norm = batch["resp_norm"].to(Config.DEVICE)
            resp_valid_mask = batch["resp_valid_mask"].to(Config.DEVICE)
            ac50_true = batch["ac50_log"].to(Config.DEVICE)
            
            # Filter out samples without valid AC50
            valid_ac50 = ~torch.isnan(ac50_true)
            if not valid_ac50.any():
                continue
            
            # Only process samples with valid AC50
            valid_ix = valid_ac50.nonzero(as_tuple=True)[0].cpu().tolist()
            smiles_sub = [batch["SMILES"][i] for i in valid_ix]
            cat_idxs = cat_idxs[valid_ac50]
            log_dose = log_dose[valid_ac50]
            resp_norm = resp_norm[valid_ac50]
            resp_valid_mask = resp_valid_mask[valid_ac50]
            ac50_true = ac50_true[valid_ac50]
            
            # No masking for AC50 prediction
            mask_positions = torch.zeros_like(resp_valid_mask, dtype=torch.bool)
            
            optimizer.zero_grad()
            _, cls_out, _ = model(
                cat_idxs, log_dose, resp_norm, resp_valid_mask, mask_positions,
                smiles_list=smiles_sub,
            )
            
            y_pred = backbone.head_ac50(cls_out).squeeze(-1)
            loss = criterion(y_pred, ac50_true)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * ac50_true.size(0)
            n_samples += ac50_true.size(0)
        
        if n_samples == 0:
            logging.info(f"Epoch {epoch}/{epochs}: No valid AC50 samples in training data!")
            continue
        
        train_mse = total_loss / n_samples
        logging.info(f"Epoch {epoch}/{epochs}, Train MSE: {train_mse:.4f} (n={n_samples})")
        
        # Validation
        if val_loader is not None:
            val_mse, val_n = _evaluate_ac50_probe(model, val_loader, criterion)
            if val_n > 0:
                logging.info(f"  Val MSE: {val_mse:.4f} (n={val_n})")


def _evaluate_ac50_probe(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
) -> Tuple[float, int]:
    """
    Evaluate AC50 probe MSE on samples with valid AC50.
    
    Returns:
        Tuple of (mse, n_samples)
    """
    model.eval()
    
    # Get the actual model (handle DataParallel)
    backbone = model.module if isinstance(model, nn.DataParallel) else model
    
    total_loss = 0.0
    n_samples = 0
    
    with torch.no_grad():
        for batch in data_loader:
            cat_idxs = batch["cat_idxs"].to(Config.DEVICE)
            log_dose = batch["log_dose"].to(Config.DEVICE)
            resp_norm = batch["resp_norm"].to(Config.DEVICE)
            resp_valid_mask = batch["resp_valid_mask"].to(Config.DEVICE)
            ac50_true = batch["ac50_log"].to(Config.DEVICE)
            
            # Filter out samples without valid AC50
            valid_ac50 = ~torch.isnan(ac50_true)
            if not valid_ac50.any():
                continue
            
            valid_ix = valid_ac50.nonzero(as_tuple=True)[0].cpu().tolist()
            smiles_sub = [batch["SMILES"][i] for i in valid_ix]
            cat_idxs = cat_idxs[valid_ac50]
            log_dose = log_dose[valid_ac50]
            resp_norm = resp_norm[valid_ac50]
            resp_valid_mask = resp_valid_mask[valid_ac50]
            ac50_true = ac50_true[valid_ac50]
            
            mask_positions = torch.zeros_like(resp_valid_mask, dtype=torch.bool)
            
            _, cls_out, _ = model(
                cat_idxs, log_dose, resp_norm, resp_valid_mask, mask_positions,
                smiles_list=smiles_sub,
            )
            y_pred = backbone.head_ac50(cls_out).squeeze(-1)
            loss = criterion(y_pred, ac50_true)
            
            total_loss += loss.item() * ac50_true.size(0)
            n_samples += ac50_true.size(0)
    
    if n_samples == 0:
        return float('nan'), 0
    
    return total_loss / n_samples, n_samples


def _pearsonr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pearson correlation; both inputs must be in the same scale (e.g. log10(AC50))."""
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if len(y_true) < 2 or len(y_pred) < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        return float("nan")
    return float(np.corrcoef(y_true, y_pred)[0, 1])


class RegressionMetrics:
    """
    Compute regression metrics (RMSE, MAE, R², Pearson).
    All AC50 values are in log10 space; any averaging across runs must be in log10.
    """
    
    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """
        Calculate regression metrics. Both must be in the same scale (e.g. log10(AC50)).
        
        Args:
            y_true: True values (log10(AC50))
            y_pred: Predicted values (log10(AC50))
            
        Returns:
            Dictionary of metrics including 'pearson'
        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        
        return {
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'pearson': _pearsonr(y_true, y_pred),
        }


# ============================================================================
# CLS Embedding Extraction and Aggregation
# ============================================================================

# Strict Curve_class2 values used for teacher-head supervision / aggregation: magnitudes 1, 2 (active),
# and 4 (inactive; no AC50). Backbone / foundation representation training may keep broader {1,2,3,4}.
# Which set is active: ``ProtocolConfig.USE_CC2`` in config.py ("strict" | "loose").

_ALLOWED_CC2_AGG_STRICT = frozenset(
    {-1.1, 1.1, -1.2, 1.2, -2.1, 2.1, -2.2, 2.2, 4.0, -4.0}
)
_ALLOWED_CC2_AGG_LOOSE = frozenset(
    {
        -1.1, 1.1, -1.2, 1.2, -1.3, 1.3, -1.4, 1.4,
        -2.1, 2.1, -2.2, 2.2, -2.3, 2.3, -2.4, 2.4,
        3.0, -3.0,
        4.0, -4.0,
    }
)


def _allowed_curve_class2_for_agg():
    """Resolve ``ALLOWED_CURVE_CLASS2_FOR_AGG`` from ``ProtocolConfig.USE_CC2`` when config is importable."""
    mode = "loose"
    try:
        from config import ProtocolConfig as _PC  # type: ignore

        mode = str(getattr(_PC, "USE_CC2", "loose")).strip().lower()
    except Exception:
        pass
    if mode == "loose":
        return _ALLOWED_CC2_AGG_LOOSE
    if mode != "strict":
        logging.warning("Unknown ProtocolConfig.USE_CC2=%r; using 'loose'", mode)
        return _ALLOWED_CC2_AGG_LOOSE
    return _ALLOWED_CC2_AGG_STRICT


ALLOWED_CURVE_CLASS2_FOR_AGG = _allowed_curve_class2_for_agg()


def _apply_output_dir(path: Path | str) -> None:
    """Set ``Config.RESULT_DIR`` and all paths derived from ``MODEL_OUTPUT_DIR`` (checkpoints, PKLs, logs)."""
    root = Path(path).expanduser().resolve()
    Config.RESULT_DIR = root
    mod = root / "assay_backbone"
    Config.MODEL_OUTPUT_DIR = mod
    Config.PKL_PATH = mod / "PKLs" / "splits.pk"
    Config.LOG_PATH = mod / "log.csv"
    Config.PROBE_PATH = mod / "probe.csv"
    Config.REPORT_PATH = mod / "report.csv"
    Config.EVALUATE_PATH = mod / "test_evaluate.csv"
    Config.PROBED_MODEL_PATH = mod / "assay_backbone_best_probed.pt"
    Config.BEST_MODEL_PATH = mod / "assay_backbone_best.pt"
    Config.LAST_MODEL_PATH = mod / "assay_backbone_last.pt"
    Config.FOUNDATION_MODEL_PATH = mod / "foundation_model.pt"


def _apply_use_cc2(mode: str) -> None:
    """Set ``Config.USE_CC2`` and refresh ``ALLOWED_CURVE_CLASS2_FOR_AGG`` (used in training loss masks)."""
    global ALLOWED_CURVE_CLASS2_FOR_AGG
    m = str(mode).strip().lower()
    Config.USE_CC2 = m
    if m == "loose":
        ALLOWED_CURVE_CLASS2_FOR_AGG = _ALLOWED_CC2_AGG_LOOSE
    elif m == "strict":
        ALLOWED_CURVE_CLASS2_FOR_AGG = _ALLOWED_CC2_AGG_STRICT
    else:
        logging.warning("Unknown USE_CC2=%r; using 'loose'", mode)
        Config.USE_CC2 = "loose"
        ALLOWED_CURVE_CLASS2_FOR_AGG = _ALLOWED_CC2_AGG_LOOSE


def _apply_no_aux_supervision() -> None:
    """Disable all supervised auxiliary losses in pretraining.

    Sets ``Config.LAMBDA = 0`` (CLS-outcome weight),
    ``Config.ASSAY_DR_OUTCOME_WEIGHT = 0`` (mean-pool DR outcome weight), and
    ``Config.ASSAY_DR_AC50_WEIGHT = 0`` (mean-pool DR AC50 weight). Phase 1 and
    foundation training then optimise only the masked-response reconstruction
    loss, producing a self-supervised backbone with no overlap between
    pretraining supervision and the Phase 2-3 probe tasks. Probe heads (Phase 2,
    Phase 3) are unaffected: they are trained on a frozen backbone with their
    own loss, regardless of these weights.
    """
    Config.LAMBDA = 0.0
    Config.ASSAY_DR_OUTCOME_WEIGHT = 0.0
    Config.ASSAY_DR_AC50_WEIGHT = 0.0


def _sync_mc_assay_curve_class_constants(mc: Any) -> None:
    """Overwrite mc's CC2 constants with this module's current values.

    :func:`mc.compute_branch_label_arrays` gates rows on ``mc.CC2_NONMECH_ACTIVE`` /
    ``mc.CC2_NONMECH_INACTIVE``. Those are assigned once when ``mc`` is imported — not from
    this script's runtime ``--use-cc2``.
    Calling this before ``compute_branch_label_arrays`` keeps branch labels aligned with
    ``cc2_allowed`` in training (same whitelist).

    NONMECH sets must match ``tox21_mc_protocol_runtime`` exactly:
    ``CC2_NONMECH_ACTIVE = {x in allowed if abs(x) < 4}`` (includes **negative** active CC2 for
    antagonist curves; do not restrict to ``v > 0``), and ``CC2_NONMECH_INACTIVE`` for
    ``abs(x) == 4`` (±4 flat).
    """
    allowed = globals().get("ALLOWED_CURVE_CLASS2_FOR_AGG")
    if not allowed:
        return
    mc.ALLOWED_CURVE_CLASS2_FOR_AGG = allowed
    if hasattr(mc, "sync_branch_cc2_label_constants"):
        mc.sync_branch_cc2_label_constants(allowed)
    elif hasattr(mc, "CC2_NONMECH_ACTIVE"):
        mc.CC2_NONMECH_ACTIVE = frozenset(x for x in allowed if abs(float(x)) < 4)
        if hasattr(mc, "CC2_NONMECH_INACTIVE"):
            mc.CC2_NONMECH_INACTIVE = frozenset(x for x in allowed if abs(float(x)) == 4)
        if hasattr(mc, "CC2_MECH_ACTIVE"):
            mc.CC2_MECH_ACTIVE = frozenset(x for x in allowed if abs(float(x)) < 4)
        if hasattr(mc, "CC2_MECH_INACTIVE"):
            mc.CC2_MECH_INACTIVE = frozenset(x for x in allowed if abs(float(x)) == 4)


def sync_cc2_whitelist_with_protocol_config(mc: Any) -> None:
    """Refresh ``ALLOWED_CURVE_CLASS2_FOR_AGG`` from ``ProtocolConfig.USE_CC2`` and mirror into ``mc``.

    Branch / ensemble runners call this after CLI or ``--set`` overrides so ``model`` globals and
    ``tox21_mc_protocol_runtime`` CC2 frozens stay aligned with
    :class:`config.ProtocolConfig` (same whitelist as curve aggregation and branch labels).
    """
    try:
        from config import ProtocolConfig as _PC  # type: ignore
    except Exception:
        _sync_mc_assay_curve_class_constants(mc)
        return
    _apply_use_cc2(str(getattr(_PC, "USE_CC2", "loose")))
    _sync_mc_assay_curve_class_constants(mc)


def filter_allowed_curve_class2(df: pd.DataFrame, allowed: set = None) -> pd.DataFrame:
    """Keep only rows whose Curve_class2 is in the allowed set; drop all other assay dose-response data."""
    if allowed is None:
        allowed = ALLOWED_CURVE_CLASS2_FOR_AGG
    if "Curve_class2" not in df.columns:
        logging.warning("Curve_class2 not in dataframe; returning df unchanged.")
        return df
    df = df.copy()
    df["Curve_class2"] = pd.to_numeric(df["Curve_class2"], errors="coerce").round(1)
    mask = df["Curve_class2"].apply(lambda x: x in allowed if pd.notna(x) else False)
    n_before = len(df)
    df = df.loc[mask].reset_index(drop=True)
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        logging.info(
            f"Filtered to allowed Curve_class2 {allowed}: kept {len(df):,} rows, dropped {n_dropped:,}."
        )
    return df


def _mark_rows_included_in_protocol_agg(df: pd.DataFrame) -> pd.Series:
    """Which replicate rows contribute to the (SMILES, Protocol_name) mean in :func:`extract_and_aggregate_cls_embeddings`.

    Mirrors the ``use_mean`` selection inside ``_agg_group`` (outcome aggregation mode + replicate mask).
    Assumes ``df`` is already restricted to allowed ``Curve_class2`` (e.g. after ``filter_allowed_curve_class2``).
    """
    agg_mode = get_outcome_aggregation_mode()
    incl = pd.Series(False, index=df.index)
    for _, group in df.groupby(["SMILES", "Protocol_name"], sort=False):
        use_group = group
        if len(use_group) == 0:
            continue
        if "outcome_collapsed" in use_group.columns:
            canon: List[str] = []
            for _, r in use_group.iterrows():
                oc = r.get("outcome_collapsed", "unknown")
                if pd.isna(oc) or str(oc).strip() == "":
                    canon.append("unknown")
                else:
                    canon.append(str(oc).strip().lower())
            final_l = resolve_aggregated_outcome_from_collapsed(canon, agg_mode)
            rmask = replicate_mask_for_curve_aggregation(canon, final_l, agg_mode)
            if rmask.any():
                use_mean = use_group.iloc[np.flatnonzero(rmask)]
            else:
                use_mean = use_group
        else:
            use_mean = use_group
        incl.loc[use_mean.index] = True
    return incl


def extract_and_aggregate_cls_embeddings(
    model: nn.Module,
    data_loader: DataLoader,
    df_source: pd.DataFrame,
    output_dir: Path,
    split_name: str = "train"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Extract CLS and dr_tokens from the model and aggregate by (SMILES, Protocol_name).
    Writes ``assay_cls_agg_{split_name}.pkl`` (e.g. ``train`` / ``val`` / ``test`` / ``foundation``).
    When ``Config.SAVE_PER_CURVE_ASSAY_EMBEDDINGS`` is True, also writes ``assay_cls_curve_{split_name}.pkl``:
    one row per replicate curve (after strict/loose ``Curve_class2`` filter), with ``include_in_protocol_agg``
    marking rows that enter the chem×protocol mean pool (same rule as aggregation).

    Phase 6 in ``main`` merges best-model split extracts into ``assay_cls_agg_full.pkl`` and
    ``assay_cls_curve_full.pkl``, and saves full-QC foundation extracts as ``assay_cls_agg_foundation.pkl``
    / ``assay_cls_curve_foundation.pkl``.
    Also creates a chemical table with SMILES (keyed by Tox21_id).

    Args:
        model: Trained model
        data_loader: DataLoader for the dataset
        df_source: Source dataframe with SMILES information
        output_dir: Directory to save outputs
        split_name: Name of the split (train/val/test/full)

    Returns:
        Tuple of (aggregated_cls_df, chemical_table_df, per_curve_df)
    """
    model.eval()
    backbone = model.module if isinstance(model, nn.DataParallel) else model
    
    logging.info(f"Extracting CLS embeddings for {split_name} set...")
    records = []
    
    with torch.no_grad():
        for batch in data_loader:
            cat_idxs = batch["cat_idxs"].to(Config.DEVICE)
            log_dose = batch["log_dose"].to(Config.DEVICE)
            resp_norm = batch["resp_norm"].to(Config.DEVICE)
            resp_valid_mask = batch["resp_valid_mask"].to(Config.DEVICE)
            
            # No masking for CLS extraction
            mask_positions = torch.zeros_like(resp_valid_mask, dtype=torch.bool)
            
            # Extract CLS and dose-response tokens
            _, cls_out, dr_tokens = model(
                cat_idxs, log_dose, resp_norm, resp_valid_mask, mask_positions,
                smiles_list=batch["SMILES"],
            )
            
            # Store with metadata (SMILES, Protocol_name, Tox21_id, Curve_class2); dr_valid_mask = which of 15 dose points were observed
            tox21_list = batch.get("Tox21_id", [None] * len(batch["SMILES"]))
            curve_class2_list = batch.get("curve_class2", None)
            oc_list = batch.get("outcome_collapsed", [None] * len(batch["SMILES"]))
            idx_list = batch.get("dataset_idx", [None] * len(batch["SMILES"]))
            for i, (smiles, proto_name) in enumerate(
                zip(batch["SMILES"], batch["Protocol_name"])
            ):
                cc2_val = float(curve_class2_list[i].item()) if curve_class2_list is not None else None
                records.append({
                    "SMILES": smiles,
                    "Protocol_name": proto_name,
                    "Tox21_id": tox21_list[i] if i < len(tox21_list) else None,
                    "Curve_class2": cc2_val,
                    "CLS": cls_out[i].cpu().numpy(),
                    "dr_tokens": dr_tokens[i].cpu().numpy(),
                    "dr_valid_mask": resp_valid_mask[i].cpu().numpy().astype(bool),
                    "outcome_collapsed": oc_list[i] if i < len(oc_list) else "unknown",
                    "dataset_idx": int(idx_list[i]) if i < len(idx_list) and idx_list[i] is not None else None,
                })
    
    logging.info(f"Extracted {len(records)} CLS and dose-response token embeddings")
    
    # Per-curve table (all extracted replicates), then same Curve_class2 gate as aggregation
    df_all = pd.DataFrame(records)
    df_allowed = filter_allowed_curve_class2(df_all.copy())
    df_allowed["include_in_protocol_agg"] = _mark_rows_included_in_protocol_agg(df_allowed).to_numpy(dtype=bool)
    df_allowed["_cls_extract_split"] = split_name

    if getattr(Config, "SAVE_PER_CURVE_ASSAY_EMBEDDINGS", True):
        curve_path = output_dir / f"assay_cls_curve_{split_name}.pkl"
        with open(curve_path, "wb") as f:
            pickle.dump(df_allowed, f)
        logging.info(
            "Saved per-curve CLS+dr_tokens (%s rows, split=%r) to %s",
            f"{len(df_allowed):,}",
            split_name,
            curve_path,
        )

    allowed_cc2 = ALLOWED_CURVE_CLASS2_FOR_AGG
    agg_mode = get_outcome_aggregation_mode()

    def _agg_group(group: pd.DataFrame) -> pd.Series:
        # Use only replicates with Curve_class2 in allowed set (same rule for single or multiple replicates)
        use_group = group
        if "Curve_class2" in group.columns and group["Curve_class2"].notna().any():
            cc2 = pd.to_numeric(group["Curve_class2"], errors="coerce").astype(float).round(1)
            mask = cc2.isin(allowed_cc2)
            if mask.any():
                use_group = group.loc[mask]
            else:
                # No replicate in allowed set — drop this (SMILES, Protocol_name)
                return pd.Series(
                    {
                        "CLS": None,
                        "dr_tokens": None,
                        "dr_valid_mask": None,
                        "_n_allowed": 0,
                        "Curve_class2": np.nan,
                    }
                )
        # Consensus inactive / winner-only pooling: mean CLS & dr_tokens over winning-class replicates only
        if "outcome_collapsed" in use_group.columns and len(use_group) > 0:
            canon: List[str] = []
            for _, r in use_group.iterrows():
                oc = r.get("outcome_collapsed", "unknown")
                if pd.isna(oc) or str(oc).strip() == "":
                    canon.append("unknown")
                else:
                    canon.append(str(oc).strip().lower())
            final_l = resolve_aggregated_outcome_from_collapsed(canon, agg_mode)
            rmask = replicate_mask_for_curve_aggregation(canon, final_l, agg_mode)
            if rmask.any():
                use_mean = use_group.iloc[np.flatnonzero(rmask)]
            else:
                use_mean = use_group
        else:
            use_mean = use_group
        cls_mean = np.stack(use_mean["CLS"].tolist()).mean(axis=0)
        dr_mean = np.stack(use_mean["dr_tokens"].tolist()).mean(axis=0)
        dr_valid = np.stack(use_group["dr_valid_mask"].tolist()).any(axis=0)
        rep_cc2 = np.nan
        if "Curve_class2" in use_mean.columns and use_mean["Curve_class2"].notna().any():
            cc_ser = pd.to_numeric(use_mean["Curve_class2"], errors="coerce").dropna().round(1)
            if len(cc_ser):
                modes = cc_ser.mode()
                rep_cc2 = float(modes.iloc[0]) if len(modes) else float(cc_ser.iloc[0])
        return pd.Series(
            {
                "CLS": cls_mean,
                "dr_tokens": dr_mean,
                "dr_valid_mask": dr_valid,
                "_n_allowed": len(use_group),
                "Curve_class2": rep_cc2,
            }
        )

    logging.info(
        f"Aggregating CLS, dr_tokens, and dr_valid_mask by (SMILES, Protocol_name); "
        f"only replicates with Curve_class2 in {allowed_cc2} (single or multiple); pairs with none allowed are dropped."
    )
    agg_df = df_allowed.groupby(["SMILES", "Protocol_name"]).apply(_agg_group).reset_index()
    dropped = (agg_df["_n_allowed"] == 0).sum()
    agg_df = agg_df[agg_df["_n_allowed"] > 0].drop(columns=["_n_allowed"])
    if dropped > 0:
        logging.info(f"Dropped {dropped} (SMILES, Protocol_name) pairs with no replicate in allowed Curve_class2 set.")
    if "Tox21_id" in df_allowed.columns and df_allowed["Tox21_id"].notna().any():
        tox21_map = df_allowed.groupby(["SMILES", "Protocol_name"])["Tox21_id"].first().to_dict()
        agg_df["Tox21_id"] = agg_df.apply(
            lambda r: tox21_map.get((r["SMILES"], r["Protocol_name"]), None), axis=1
        )
    
    logging.info(f"Aggregated to {len(agg_df)} unique (SMILES, Protocol_name) pairs")
    
    # Create chemical table: one SMILES per Tox21_id
    chem_df = (
        df_source
        .groupby("Tox21_id")
        .agg({"SMILES": "first"})
        .reset_index()
    )
    
    # Save outputs
    output_dir.mkdir(parents=True, exist_ok=True)
    
    agg_path = output_dir / f"assay_cls_agg_{split_name}.pkl"
    with open(agg_path, "wb") as f:
        pickle.dump(agg_df, f)
    logging.info(f"Saved aggregated CLS: {agg_path}")
    
    chem_path = output_dir / "chem_table.csv"
    if not chem_path.exists():  # Only save once
        chem_df.to_csv(chem_path, index=False, float_format='%.4f')
        logging.info(f"Saved chemical table: {chem_path}")
    
    return agg_df, chem_df, df_allowed


# Seven CC2 buckets for embedding viz (no −4 class in Tox21; flat = +4 only).
# Sets follow Tox21 Curve_class2 taxonomy: two positive-active tiers, two negative-active,
# hill-shaped ±3, flat +4 (inactive).
_CC2_BUCKET_POS_HQ = frozenset({1.1, 1.2, 2.1, 2.2})
_CC2_BUCKET_NEG_HQ = frozenset({-1.1, -1.2, -2.1, -2.2})
_CC2_BUCKET_POS_EXT = frozenset({1.3, 1.4, 2.3, 2.4})
_CC2_BUCKET_NEG_EXT = frozenset({-1.3, -1.4, -2.3, -2.4})
_CC2_BUCKET_LABELS = (
    "+ HQ {1.1,1.2,2.1,2.2}",           # 0
    "− HQ {−1.1,−1.2,−2.1,−2.2}",     # 1
    "+ ext {1.3,1.4,2.3,2.4}",        # 2
    "− ext {−1.3,−1.4,−2.3,−2.4}",    # 3
    "{+3}",                            # 4  (3.0)
    "{−3}",                            # 5  (−3.0)
    "{+4} inactive",                   # 6  (4.0)
)
# Greens for positive tiers, reds for negative tiers; ±3 neutral chroma; {+4} flat gray (see scatter).
_CC2_SCATTER_COLORS = (
    "#0b6e4f",  # pos HQ — dark green
    "#9b2226",  # neg HQ — dark red
    "#62d4a6",  # pos ext — light green (same family as pos HQ)
    "#f4a698",  # neg ext — light coral (same family as neg HQ)
    "#c9a227",  # +3 — gold / ochre (between pos/neg chroma)
    "#5c6bc0",  # −3 — indigo (distinct from red/green families)
    "#8a8a8a",  # +4 inactive — neutral gray (edgewidth in plot makes it pop)
)
# Strict + t-SNE: keep classic HQ emphasis (Wong-style blue / vermillion); non-HQ buckets use
# ``_CC2_SCATTER_COLORS[2:]`` so each additional group is distinct (replaces single gray lump).
_CC2_TSNE_STRICT_POS_HQ = "#0072B2"
_CC2_TSNE_STRICT_NEG_HQ = "#D55E00"
_CC2_TSNE_STRICT_POINT_EDGE = "#2F2F2F"
_CC2_TSNE_STRICT_EDGE_WIDTH = 0.22
_CC2_TSNE_STRICT_S_HQ = 11
_CC2_TSNE_STRICT_S_OTHER = 8


def _cc2_to_seven_bucket(val: Any) -> int:
    """Map representative Curve_class2 to bucket index 0..6, or -1 if outside the seven groups."""
    if val is None or (isinstance(val, float) and np.isnan(val)) or pd.isna(val):
        return -1
    x = float(val)
    for v in _CC2_BUCKET_POS_HQ:
        if np.isclose(x, v, rtol=0.0, atol=1e-4):
            return 0
    for v in _CC2_BUCKET_NEG_HQ:
        if np.isclose(x, v, rtol=0.0, atol=1e-4):
            return 1
    for v in _CC2_BUCKET_POS_EXT:
        if np.isclose(x, v, rtol=0.0, atol=1e-4):
            return 2
    for v in _CC2_BUCKET_NEG_EXT:
        if np.isclose(x, v, rtol=0.0, atol=1e-4):
            return 3
    if np.isclose(x, 3.0, rtol=0.0, atol=1e-4):
        return 4
    if np.isclose(x, -3.0, rtol=0.0, atol=1e-4):
        return 5
    if np.isclose(x, 4.0, rtol=0.0, atol=1e-4):
        return 6
    return -1


def _fit_2d_embedding_viz(X: np.ndarray, method: str, random_state: int) -> np.ndarray:
    n = X.shape[0]
    if n < 3:
        raise ValueError("Need at least 3 samples for 2D embedding.")
    if method == "tsne":
        perp = max(5, min(30, n // 4))
        return TSNE(
            n_components=2,
            perplexity=perp,
            learning_rate="auto",
            init="pca",
            random_state=random_state,
        ).fit_transform(X)
    if method == "umap":
        if umap is None:
            raise RuntimeError("umap-learn not installed; use --embedding-methods tsne or pip install umap-learn")
        n_neighbors = max(2, min(15, n - 1))
        return umap.UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=0.1,
            metric="cosine",
            random_state=random_state,
        ).fit_transform(X)
    raise ValueError(f"Unknown method {method!r}")


def _CC2_tsne_strict_bucket_style(bucket: int) -> Tuple[str, float, int, float, int]:
    """Edge color, linewidth, size, alpha, zorder for strict-mode t-SNE (HQ slightly larger)."""
    if bucket in (0, 1):
        return (
            _CC2_TSNE_STRICT_POINT_EDGE,
            _CC2_TSNE_STRICT_EDGE_WIDTH,
            _CC2_TSNE_STRICT_S_HQ,
            1.0,
            3,
        )
    if bucket == 6:
        return ("#1a1a1a", 0.45, 11, 0.88, 1)
    return (_CC2_TSNE_STRICT_POINT_EDGE, _CC2_TSNE_STRICT_EDGE_WIDTH, _CC2_TSNE_STRICT_S_OTHER, 0.72, 2)


def _scatter_cc2_bucket_color_for_tsne_strict(bucket: int) -> str:
    """HQ buckets keep classic t-SNE palette; other buckets use distinct ``_CC2_SCATTER_COLORS``."""
    if bucket == 0:
        return _CC2_TSNE_STRICT_POS_HQ
    if bucket == 1:
        return _CC2_TSNE_STRICT_NEG_HQ
    return _CC2_SCATTER_COLORS[bucket]


def _scatter_cc2_buckets(
    coords: np.ndarray,
    y: np.ndarray,
    path: Path,
    title: str,
    *,
    embedding_method: str = "umap",
    use_cc2: str = "loose",
) -> None:
    """Scatter CC2 buckets on 2D coords.

    * **UMAP** — always seven colors from ``_CC2_SCATTER_COLORS`` (strict vs loose unchanged).
    * **t-SNE + loose** — same seven colors as UMAP (white figure for contrast).
    * **t-SNE + strict** — classic blue/orange for ±HQ; buckets 2–6 each get a distinct color from
      the extended palette (same hexes as loose buckets 2–6, not a single gray).
    """
    if plt is None:
        raise RuntimeError("matplotlib is required for embedding plots (pip install matplotlib).")
    y = np.asarray(y, dtype=np.int64).ravel()
    ml = embedding_method.strip().lower()
    cc2 = str(use_cc2).strip().lower()
    if cc2 not in ("strict", "loose"):
        cc2 = "loose"

    fig, ax = plt.subplots(figsize=(8.5, 7))
    tsne = ml == "tsne"
    if tsne:
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")

    # Draw flat +4 (inactive) first so saturated agonist/antagonist families sit on top in dense regions.
    draw_order = (6, 0, 1, 2, 3, 4, 5)
    for b in draw_order:
        m = y == b
        if not np.any(m):
            continue
        if not tsne or cc2 == "loose":
            color = _CC2_SCATTER_COLORS[b]
        else:
            color = _scatter_cc2_bucket_color_for_tsne_strict(b)

        if not tsne or cc2 == "loose":
            if b == 6:
                ax.scatter(
                    coords[m, 0],
                    coords[m, 1],
                    s=11,
                    alpha=0.88,
                    c=color,
                    edgecolors="#1a1a1a",
                    linewidths=0.45,
                    label=_CC2_BUCKET_LABELS[b],
                    zorder=1,
                )
            else:
                ax.scatter(
                    coords[m, 0],
                    coords[m, 1],
                    s=8,
                    alpha=0.72,
                    c=color,
                    label=_CC2_BUCKET_LABELS[b],
                    zorder=2,
                )
        else:
            # strict + t-SNE
            ec, lw, s, alpha, z = _CC2_tsne_strict_bucket_style(b)
            ax.scatter(
                coords[m, 0],
                coords[m, 1],
                s=s,
                alpha=alpha,
                c=color,
                edgecolors=ec,
                linewidths=lw,
                label=_CC2_BUCKET_LABELS[b],
                zorder=z,
            )

    ax.set_title(title)
    if tsne:
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
    else:
        ax.set_xlabel("dim-1")
        ax.set_ylabel("dim-2")
    ax.legend(markerscale=1.4, fontsize=7, loc="best", framealpha=0.92)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    save_kw: Dict[str, Any] = {"dpi": 150}
    if tsne:
        save_kw["facecolor"] = "white"
        save_kw["edgecolor"] = "none"
    fig.savefig(path, **save_kw)
    plt.close(fig)


def run_embedding_cc2_bucket_analysis(
    agg_df: pd.DataFrame,
    out_dir: Path,
    *,
    max_viz: int = 8000,
    methods: Tuple[str, ...] = ("umap", "tsne"),
    random_state: int = 0,
) -> None:
    """UMAP/t-SNE of CLS embeddings colored by seven CC2 buckets (HQ, extended, ±3, flat +4)."""
    if plt is None:
        logging.warning("matplotlib not installed; skipping CC2-bucket embedding plots.")
        return
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if "CLS" not in agg_df.columns or "Curve_class2" not in agg_df.columns:
        logging.warning("agg_df missing CLS or Curve_class2; skipping CC2-bucket embedding analysis.")
        return

    buckets = np.array([_cc2_to_seven_bucket(v) for v in agg_df["Curve_class2"]], dtype=np.int64)
    ok = buckets >= 0
    n_ok = int(ok.sum())
    n_tot = len(agg_df)
    counts = {_CC2_BUCKET_LABELS[j]: int((buckets == j).sum()) for j in range(len(_CC2_BUCKET_LABELS))}
    logging.info(
        "CC2-bucket embedding (7 groups): labeled rows %s / %s total; per-bucket %s",
        n_ok,
        n_tot,
        counts,
    )
    if n_ok < 3:
        logging.warning("Too few rows in seven CC2 buckets (%s); skipping 2D embedding.", n_ok)
        summary = {"skipped": True, "reason": "too_few_labeled_rows", "n_ok": n_ok, "counts": counts}
        with open(out_dir / "cc2_bucket_embedding_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return

    X_list = []
    y_list = []
    for i in range(len(agg_df)):
        if not ok[i]:
            continue
        cl = agg_df.iloc[i]["CLS"]
        if cl is None:
            continue
        X_list.append(np.asarray(cl, dtype=np.float64).ravel())
        y_list.append(buckets[i])
    if len(X_list) < 3:
        logging.warning("Too few valid CLS vectors for CC2-bucket plot.")
        return

    X = np.stack(X_list, axis=0)
    y = np.asarray(y_list, dtype=np.int64)

    if X.shape[0] > max_viz:
        try:
            frac = max_viz / float(X.shape[0])
            X, _, y, _ = train_test_split(
                X, y, train_size=frac, stratify=y, random_state=random_state
            )
        except ValueError:
            rng = np.random.default_rng(random_state)
            idx = rng.choice(X.shape[0], size=max_viz, replace=False)
            X, y = X[idx], y[idx]

    cc2_summary = str(getattr(Config, "USE_CC2", "loose")).strip().lower()
    if cc2_summary not in ("strict", "loose"):
        cc2_summary = "loose"

    summary: Dict[str, Any] = {
        "n_plotted": int(X.shape[0]),
        "max_viz": max_viz,
        "use_cc2_for_plot_styling": cc2_summary,
        "bucket_counts_in_plot": {
            _CC2_BUCKET_LABELS[j]: int((y == j).sum()) for j in range(len(_CC2_BUCKET_LABELS))
        },
        "bucket_definitions": {
            _CC2_BUCKET_LABELS[0]: sorted(_CC2_BUCKET_POS_HQ),
            _CC2_BUCKET_LABELS[1]: sorted(_CC2_BUCKET_NEG_HQ),
            _CC2_BUCKET_LABELS[2]: sorted(_CC2_BUCKET_POS_EXT),
            _CC2_BUCKET_LABELS[3]: sorted(_CC2_BUCKET_NEG_EXT),
            _CC2_BUCKET_LABELS[4]: [3.0],
            _CC2_BUCKET_LABELS[5]: [-3.0],
            _CC2_BUCKET_LABELS[6]: [4.0],
        },
        "methods": [],
        "plot_data_npz": {},
        "embedding_random_state": {},
    }

    for meth in methods:
        ml = meth.strip().lower()
        if not ml:
            continue
        if ml == "umap" and umap is None:
            logging.warning("Skipping UMAP (umap-learn not installed).")
            continue
        try:
            rs = int(random_state) + (17 if ml == "umap" else 0)
            coords = _fit_2d_embedding_viz(X, ml, random_state=rs)
            title = f"CLS — CC2 buckets ({ml.upper()})"
            path_png = out_dir / f"cls_cc2_buckets_{ml}.png"
            _scatter_cc2_buckets(
                coords, y, path_png, title,
                embedding_method=ml,
                use_cc2=cc2_summary,
            )
            summary["methods"].append(ml)
            logging.info("Wrote CC2-bucket plot: %s", path_png)
            plot_npz = out_dir / f"cls_cc2_buckets_{ml}_plot_data.npz"
            np.savez_compressed(
                plot_npz,
                coords=np.asarray(coords, dtype=np.float64),
                bucket=np.asarray(y, dtype=np.int64),
            )
            summary["plot_data_npz"][ml] = plot_npz.name
            summary["embedding_random_state"][ml] = int(rs)
            logging.info("Wrote CC2-bucket plot coordinates: %s", plot_npz)
        except Exception as ex:
            logging.warning("CC2-bucket %s plot failed: %s", ml, ex)

    with open(out_dir / "cc2_bucket_embedding_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logging.info("CC2-bucket embedding analysis done. Output: %s", out_dir)


class AC50ProbeEvaluator:
    """Evaluates AC50 regression probe with detailed metrics."""
    
    def __init__(self, model: nn.Module, device: torch.device):
        """
        Initialize evaluator.
        
        Args:
            model: Trained model with AC50 head
            device: Device to run evaluation on
        """
        self.model = model.to(device)
        self.device = device
        self.metrics = RegressionMetrics()
        # Get the actual model (handle DataParallel)
        self.backbone = model.module if isinstance(model, nn.DataParallel) else model
    
    @torch.no_grad()
    def evaluate(
        self,
        test_loader: DataLoader,
        out_pred_csv: Optional[Path] = None,
        out_proto_csv: Optional[Path] = None,
    ) -> Tuple[Dict[str, float], pd.DataFrame]:
        """
        Evaluate model and compute metrics.
        Only evaluates on samples with valid AC50 values.
        ac50_true and ac50_pred are both log10(AC50); any averaging across
        iterations (e.g. iter_mc) must be done in log10 space (mean of log10 values).
        
        Args:
            test_loader: Test data loader
            out_pred_csv: Optional path to save predictions
            out_proto_csv: Optional path to save per-protocol metrics
            
        Returns:
            Tuple of (overall_metrics, per_protocol_metrics)
        """
        self.model.eval()
        
        all_true = []
        all_pred = []
        all_proto = []
        all_smiles = []
        
        for batch in test_loader:
            cat_idxs = batch["cat_idxs"].to(self.device)
            log_dose = batch["log_dose"].to(self.device)
            resp_norm = batch["resp_norm"].to(self.device)
            resp_valid_mask = batch["resp_valid_mask"].to(self.device)
            ac50_true = batch["ac50_log"].to(self.device)
            
            # Filter out samples without valid AC50
            valid_ac50 = ~torch.isnan(ac50_true)
            if not valid_ac50.any():
                continue
            
            # Use same index order as filtered tensors so true/pred stay aligned (both log10(AC50))
            valid_ix = valid_ac50.nonzero(as_tuple=True)[0].cpu().tolist()
            smiles_batch = [batch["SMILES"][i] for i in valid_ix]
            prot_names = [batch["Protocol_name"][i] for i in valid_ix]
            
            # Filter tensors
            cat_idxs = cat_idxs[valid_ac50]
            log_dose = log_dose[valid_ac50]
            resp_norm = resp_norm[valid_ac50]
            resp_valid_mask = resp_valid_mask[valid_ac50]
            ac50_true = ac50_true[valid_ac50]
            
            mask_positions = torch.zeros_like(resp_valid_mask, dtype=torch.bool)
            
            _, cls_out, _ = self.model(
                cat_idxs, log_dose, resp_norm, resp_valid_mask, mask_positions,
                smiles_list=smiles_batch,
            )
            y_pred = self.backbone.head_ac50(cls_out).squeeze(-1)
            
            all_true.extend(ac50_true.cpu().numpy().tolist())
            all_pred.extend(y_pred.cpu().numpy().tolist())
            all_proto.extend(prot_names)
            all_smiles.extend(smiles_batch)
        
        if len(all_true) == 0:
            logging.info("WARNING: No valid AC50 samples found for evaluation!")
            return {}, pd.DataFrame()
        
        # Build predictions DataFrame (ac50_true and ac50_pred are both log10(AC50))
        df_pred = pd.DataFrame({
            "SMILES": all_smiles,
            "Protocol_name": all_proto,
            "ac50_true": all_true,
            "ac50_pred": all_pred,
        })
        
        # Overall metrics (RMSE/MAE in log10 space; Pearson and R² on log10 values)
        overall_metrics = self.metrics(df_pred["ac50_true"], df_pred["ac50_pred"])
        logging.info(f"Overall AC50 metrics (n={len(df_pred)}):", overall_metrics)
        
        # Per-protocol metrics (ac50_true and ac50_pred are both log10(AC50))
        proto_metrics = []
        for proto, group in df_pred.groupby("Protocol_name"):
            m = self.metrics(group["ac50_true"], group["ac50_pred"])
            proto_metrics.append({
                "Protocol_name": proto,
                "n_samples": len(group),
                "rmse": m["rmse"],
                "mae": m["mae"],
                "r2": m["r2"],
                "pearson": m["pearson"],
            })
        df_proto = pd.DataFrame(proto_metrics).sort_values("rmse")
        
        # Save CSVs
        if out_pred_csv is not None:
            df_pred.to_csv(out_pred_csv, index=False, float_format='%.4f')
            logging.info(f"Saved predictions to {out_pred_csv}")
        
        if out_proto_csv is not None:
            df_proto.to_csv(out_proto_csv, index=False, float_format='%.4f')
            logging.info(f"Saved per-protocol metrics to {out_proto_csv}")
        
        return overall_metrics, df_proto


def _log_config():

    logging.info(f"hidden dimension:   {Config.HIDDEN_SIZE}")
    logging.info(f"categorical dim:    {Config.CAT_EMB_SIZE}")
    logging.info(f"dose mlp hid:       {Config.DOSE_MLP_HID}")
    logging.info(f"resp mlp hid:       {Config.RESP_MLP_HID}")
    logging.info(f"number layers:      {Config.NUM_LAYERS}")
    logging.info(f"number heads:       {Config.NUM_HEADS}")
    logging.info(f"drop out:           {Config.DROPOUT}")
    logging.info(f"batch size:         {Config.BATCH_SIZE}")
    logging.info(f"max epochs:         {Config.EPOCHS}")
    logging.info(f"max probe epochs:   {Config.EPOCHS_PROBE}")
    logging.info(f"learning rate:      {Config.LR}")
    logging.info(f"weight decay:       {Config.WEIGHT_DECAY}")
    logging.info(f"mask ratio:         {Config.MASK_RATIO}")
    logging.info(f"dr outcome weight:  {Config.ASSAY_DR_OUTCOME_WEIGHT}")
    logging.info(f"dr ac50 weight:     {Config.ASSAY_DR_AC50_WEIGHT}")
    logging.info(f"cls outcome weight: {Config.LAMBDA}")
    logging.info(f"agonist weight:     {Config.AGONIST_WEIGHT}")
    logging.info(f"antagonist weight:  {Config.ANTAGONIST_WEIGHT}")
    logging.info(f"focal gamma:        {Config.FOCAL_GAMMA}")
    logging.info(f"percent train:      {Config.RANDOM_TRAINING}")
    logging.info(f"data path:          {Config.DATA_PATH}")
    logging.info(f"result dir:         {Config.RESULT_DIR}")
    logging.info(f"model out dir:      {Config.MODEL_OUTPUT_DIR}")
    logging.info(f"pkl path:           {Config.PKL_PATH}")
    logging.info(f"use_cc2:            {getattr(Config, 'USE_CC2', 'loose')}")
    logging.info(f"allowed CC2 count:  {len(ALLOWED_CURVE_CLASS2_FOR_AGG)}")
    logging.info(f"zero dr assay ctx:  {Config.ASSAY_ZERO_DR_ASSAY_CTX}")


# ============================================================================
# Main Entry Point
# ============================================================================

def main(
    *,
    output_dir: Optional[Path] = None,
    use_cc2: Optional[str] = None,
    random_encoder: bool = False,
    shuffle_assay_context: bool = False,
    swap_resp_across_batch: bool = False,
    shuffle_resp_curve_phase1: bool = False,
    zero_dr_assay_ctx: bool = False,
    shuffle_resp_curve_testdata: bool = False,
    no_aux_supervision: bool = False,
    embedding_cc2_viz: bool = False,
    embedding_max_viz: int = 8000,
    embedding_methods: str = "umap,tsne",
) -> None:
    """Main training pipeline.

    - ``output_dir``: if set, root results folder (``MODEL_OUTPUT_DIR`` becomes ``<output_dir>/assay_backbone``).
    - ``use_cc2``: if set, ``strict`` or ``loose`` for ``ALLOWED_CURVE_CLASS2_FOR_AGG``; otherwise import-time / ``config.ProtocolConfig`` default.
    - ``random_encoder``: re-init all backbone weights (analogous in spirit to ensemble ``USE_RANDOM_CHEMBERTA``).
    - ``shuffle_assay_context``: within each **training** batch only, permute ``cat_idxs`` rows so protocol/metadata embeddings do not match the dose--response curve. Validation/test are unchanged.
    - ``swap_resp_across_batch``: Phase 1 and foundation training only, jointly permute ``resp_norm``, ``log_dose``, and ``resp_valid_mask`` across batch rows while keeping ``cat_idxs`` and outcome labels row-aligned. Probe phases use normal unswapped batches.
    - ``shuffle_resp_curve_phase1``: shuffle ``resp_norm`` within each row (dose grid unchanged) for both Phase 1 training **and** validation. Outcome loss is kept active — labels describe compound biology, not input curve shape. Tests whether dose-response ordering is necessary for learning useful representations.
    - ``zero_dr_assay_ctx``: sets ``Config.ASSAY_ZERO_DR_ASSAY_CTX`` before any backbone is built; DR token inputs omit ``assay_ctx`` (dose+response only). CLS still receives ``assay_ctx``.
    - ``shuffle_resp_curve_testdata``: probe train/val use clean DR; at test time (Phase 2b) ``resp_norm`` is shuffled within each row. Drop vs. clean test measures reliance on dose-response ordering. Requires ``RUN_PROBE_PHASES=True``.
    - ``embedding_cc2_viz``: after Phase 6, run UMAP/t-SNE on CLS with **seven** CC2 buckets.
    """
    set_seed()

    if output_dir is not None:
        _apply_output_dir(output_dir)
    if use_cc2 is not None:
        _apply_use_cc2(use_cc2)
    if zero_dr_assay_ctx:
        Config.ASSAY_ZERO_DR_ASSAY_CTX = True
    if no_aux_supervision:
        _apply_no_aux_supervision()

    ensure_directory(Config.RESULT_DIR, name="RESULT_DIR")
    ensure_directory(Config.MODEL_OUTPUT_DIR, name="MODEL_OUTPUT_DIR")
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(Config.MODEL_OUTPUT_DIR / "phase1_model.log"),
            logging.StreamHandler()
        ],
        force=True
    )
    _log_config()
    logging.info(
        "Run: output_dir=%s use_cc2=%s | ablation random_encoder=%s shuffle_assay_context=%s swap_resp_across_batch=%s shuffle_resp_curve_phase1=%s zero_dr_assay_ctx=%s (Config.ASSAY_ZERO_DR_ASSAY_CTX=%s) shuffle_resp_curve_testdata=%s no_aux_supervision=%s",
        str(Config.RESULT_DIR),
        getattr(Config, "USE_CC2", None),
        random_encoder,
        shuffle_assay_context,
        swap_resp_across_batch,
        shuffle_resp_curve_phase1,
        zero_dr_assay_ctx,
        getattr(Config, "ASSAY_ZERO_DR_ASSAY_CTX", False),
        shuffle_resp_curve_testdata,
        no_aux_supervision,
    )
    
    # Load and preprocess data
    logging.info("Loading data...")
    df_raw = read_data(Config.DATA_PATH)
    logging.info(f"Before QC: {df_raw.shape}")
    if "Assay_outcome" in df_raw.columns:
        logging.info("Label counts (before QC):")
        for label, count in df_raw["Assay_outcome"].value_counts().sort_index().items():
            logging.info(f"  {label}: {count:,}")

    df_qc = filter_qc(df_raw).copy()
    logging.info(f"After QC: {df_qc.shape}")
    
    df_qc = enforce_curve_class_consistency(df_qc)
    df_qc = ensure_is_ratio(df_qc)
    df_qc = ensure_smiles(df_qc)
    
    # Prepare AC50 column (but don't filter yet - only needed for AC50 probe)
    # Treat AC50 == 0.0 as invalid (nan) before log10 transformation
    df_qc["AC50"] = pd.to_numeric(df_qc["AC50"], errors="coerce")
    df_qc.loc[df_qc["AC50"] == 0.0, "AC50"] = np.nan
    df_qc["ac50_log"] = np.where(
        df_qc["AC50"] > 0,
        np.log10(df_qc["AC50"]),
        np.nan
    )
    
    n_with_ac50 = (df_qc["AC50"] > 0).sum()
    logging.info(f"Rows with valid AC50: {n_with_ac50:,} ({n_with_ac50/len(df_qc)*100:.1f}%)")

    # Collapse outcomes to 4 biological categories (inactive, agonist, antagonist, cytotoxic); others → 'unknown'
    if "Assay_outcome" in df_qc.columns:
        df_qc["outcome_collapsed"] = df_qc["Assay_outcome"].apply(collapse_outcome)
        logging.info("Collapsed outcome counts (after QC + Curve_class2 filter, before split):")
        for label, count in df_qc["outcome_collapsed"].value_counts().sort_index().items():
            logging.info(f"  {label}: {count:,}")
    
    # Split data (using ALL QC'd data, not just those with AC50)
    logging.info("\nSplitting data...")
    train_df, val_df, test_df = grouped_split_by_smiles(df_qc)

    # Report both SMILES counts and row counts
    n_train_smiles = train_df["SMILES"].nunique()
    n_val_smiles = val_df["SMILES"].nunique()
    n_test_smiles = test_df["SMILES"].nunique()
    total_smiles = n_train_smiles + n_val_smiles + n_test_smiles

    logging.info(f"\nSMILES counts (70/15/15 split):")
    logging.info(f"  Train: {n_train_smiles:,} ({n_train_smiles/total_smiles*100:.1f}%)")
    logging.info(f"  Val:   {n_val_smiles:,} ({n_val_smiles/total_smiles*100:.1f}%)")
    logging.info(f"  Test:  {n_test_smiles:,} ({n_test_smiles/total_smiles*100:.1f}%)")
    logging.info(f"  Total: {total_smiles:,}")
    
    logging.info(f"\nRow counts (affected by replicates per sample):")
    logging.info(f"  Train: {len(train_df):,} ({len(train_df)/len(df_qc)*100:.1f}%)")
    logging.info(f"  Val:   {len(val_df):,} ({len(val_df)/len(df_qc)*100:.1f}%)")
    logging.info(f"  Test:  {len(test_df):,} ({len(test_df)/len(df_qc)*100:.1f}%)")
    logging.info(f"  Total: {len(df_qc):,}")
    # Outcome counts per split (to verify ~15% of each outcome in val/test)
    if "Assay_outcome" in val_df.columns:
        logging.info("\nValidation set outcome counts (curves with that label):")
        for label, count in val_df["Assay_outcome"].value_counts().sort_index().items():
            logging.info(f"  {label}: {count:,}")
        logging.info("Test set outcome counts (curves with that label):")
        for label, count in test_df["Assay_outcome"].value_counts().sort_index().items():
            logging.info(f"  {label}: {count:,}")
    
    # Build vocabularies
    logging.info("Building vocabularies...")
    cat_fields = ['Protocol_name', 'Target_category', 'Cell_type', 'Mode', 'Technology', 'is_ratio']
    vocabs = {col: build_vocab(df_qc[col], add_unknown=True) for col in cat_fields}
    # Outcome vocab: fixed canonical order so model.py and tox21_mc_protocol_runtime (and any consumer) share 0=inactive, 1=agonist, 2=antagonist, 3=cytotoxic.
    OUTCOME_CANONICAL_ORDER = ["inactive", "agonist", "antagonist", "cytotoxic"]
    vocabs["Assay_outcome"] = {name: i for i, name in enumerate(OUTCOME_CANONICAL_ORDER)}
    
    logging.info(f"Vocab sizes: { {k: len(v) for k, v in vocabs.items()} }")
    
    # Save vocabularies and preprocessing artifacts
    artifacts_dir = Config.MODEL_OUTPUT_DIR / "preprocessing"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    
    vocab_path = artifacts_dir / "vocabs.pkl"
    with open(vocab_path, "wb") as f:
        pickle.dump(vocabs, f)
    logging.info(f"Saved vocabularies to: {vocab_path}")
    
    # Compute normalization statistics
    logging.info("Computing normalization statistics...")
    train_df_frac = subsample_train_df(train_df)
    norm_stats = winsorize_normalize(train_df_frac)
    
    norm_stats_path = artifacts_dir / "norm_stats.pkl"
    with open(norm_stats_path, "wb") as f:
        pickle.dump(norm_stats, f)
    logging.info(f"Saved normalization stats to: {norm_stats_path}")
    
    # Create datasets
    logging.info("Creating datasets...")
    train_dataset = AssayDataset(train_df_frac, vocabs, norm_stats)
    val_dataset = AssayDataset(val_df, vocabs, norm_stats)
    test_dataset = AssayDataset(test_df, vocabs, norm_stats)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True,
    )
    
    # Initialize model
    logging.info("Initializing model...")
    base_model = AssayTransformer(vocabs)
    model = _wrap_assay_model(base_model)
    if random_encoder:
        _apply_random_encoder_ablation(model)
        logging.info("Applied random-encoder ablation (full backbone re-init).")

    _count_mod = model.module if isinstance(model, nn.DataParallel) else model
    total, trainable = count_parameters(_count_mod)
    logging.info(f"Total parameters: {total:,}")
    logging.info(f"Trainable parameters: {trainable:,}")
    
    # Phase 1: Pre-train backbone
    logging.info("\n" + "="*80)
    logging.info("PHASE 1: Pre-training Backbone (with train/val/test splits)")
    logging.info("="*80)
    train_and_validate(
        model,
        train_loader,
        val_loader,
        vocabs,
        shuffle_assay_context=shuffle_assay_context,
        swap_resp_across_batch=swap_resp_across_batch,
        shuffle_resp_curve_phase1=shuffle_resp_curve_phase1,
        zero_dr_assay_ctx=zero_dr_assay_ctx,
    )

    if getattr(Config, "RUN_PROBE_PHASES", False):
        # Phase 2: Outcome probe — train and val on clean DR
        logging.info("\n" + "="*80)
        logging.info("PHASE 2: Training Outcome Classification Probe")
        logging.info("="*80)
        probe_model = _load_best_model(vocabs)
        train_outcome_probe(probe_model, train_loader, val_loader, vocabs)

        # Phase 2a: probe trained on clean DR, test on clean DR (baseline)
        logging.info("\n--- Phase 2a: probe clean → test clean ---")
        evaluate_outcome_probe(
            probe_model, test_loader, vocabs,
            out_suffix="_phase2a_probe_clean_test_clean",
        )

        if shuffle_resp_curve_testdata:
            # Phase 2b: probe trained on clean DR, test on shuffled DR
            # Distribution mismatch: probe boundary fit to clean-CLS; shuffled-CLS lands elsewhere.
            logging.info("\n--- Phase 2b: probe clean → test shuffled ---")
            evaluate_outcome_probe(
                probe_model, test_loader, vocabs,
                shuffle_resp_within_curve=True,
                out_suffix="_phase2b_probe_clean_test_shuffled",
            )

            # Train a second probe on shuffled DR for Phases 2c and 2d
            logging.info("\n--- Training second probe on SHUFFLED DR (for Phases 2c and 2d) ---")
            probe_model_shuf = _load_best_model(vocabs)
            train_outcome_probe(
                probe_model_shuf, train_loader, val_loader, vocabs,
                shuffle_resp_within_curve=True,
            )

            # Phase 2c: probe trained on shuffled DR, test on shuffled DR (matched shuffled)
            logging.info("\n--- Phase 2c: probe shuffled → test shuffled ---")
            evaluate_outcome_probe(
                probe_model_shuf, test_loader, vocabs,
                shuffle_resp_within_curve=True,
                out_suffix="_phase2c_probe_shuffled_test_shuffled",
            )

            # Phase 2d: probe trained on shuffled DR, test on clean DR (reverse mismatch)
            # Tests whether probe mismatch is symmetric. If 2d ≈ 2b, the issue is pure
            # distribution mismatch. If 2d ≈ 2a, shuffled-trained probes generalize to clean
            # inputs but not vice versa — suggesting shuffled representations are more general.
            logging.info("\n--- Phase 2d: probe shuffled → test clean ---")
            evaluate_outcome_probe(
                probe_model_shuf, test_loader, vocabs,
                shuffle_resp_within_curve=False,
                out_suffix="_phase2d_probe_shuffled_test_clean",
            )

        # Phase 3: AC50 probe (optional; AC50 is done in mc_ensemble script)
        logging.info("\n" + "="*80)
        logging.info("PHASE 3: Training AC50 Regression Probe")
        logging.info("="*80)
        ac50_model = _load_best_model(vocabs)
        train_ac50_probe(ac50_model, train_loader, val_loader)

        # Phase 4: Evaluating AC50 Probe
        logging.info("\n" + "="*80)
        logging.info("PHASE 4: Evaluating AC50 Probe")
        logging.info("="*80)
        evaluator = AC50ProbeEvaluator(ac50_model, Config.DEVICE)
        logging.info("\nValidation Set:")
        evaluator.evaluate(
            val_loader,
            out_pred_csv=Config.MODEL_OUTPUT_DIR / "ac50_val_predictions.csv",
            out_proto_csv=Config.MODEL_OUTPUT_DIR / "ac50_val_per_protocol.csv",
        )
        logging.info("\nTest Set:")
        evaluator.evaluate(
            test_loader,
            out_pred_csv=Config.MODEL_OUTPUT_DIR / "ac50_test_predictions.csv",
            out_proto_csv=Config.MODEL_OUTPUT_DIR / "ac50_test_per_protocol.csv",
        )
    else:
        logging.info("\nSkipping Phases 2–4 (outcome and AC50 are done in mc_ensemble script). Set RUN_PROBE_PHASES=True to run probes.")

    # Phase 5: Retrain on 100% data for foundation model
    logging.info("\n" + "="*80)
    logging.info("PHASE 5: Retraining on 100% Data for Foundation Model")
    logging.info("="*80)
    
    # Always 100% of QC rows/SMILES for foundation_model.pt and assay_cls_agg_foundation.pkl (independent of RANDOM_TRAINING).
    full_df = subsample_train_df(df_qc, frac=1.0, seed=Config.SEED)
    if len(full_df) != len(df_qc):
        logging.warning(
            "Foundation full_df length %s != df_qc %s — unexpected; foundation should match full QC.",
            len(full_df),
            len(df_qc),
        )
    logging.info(
        "Foundation Phases 5–6: training and CLS extraction on full QC (%s rows, RANDOM_TRAINING=%s applies only to Phase 1).",
        len(full_df),
        Config.RANDOM_TRAINING,
    )
    full_dataset = AssayDataset(full_df, vocabs, norm_stats)
    full_loader = DataLoader(
        full_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=Config.NUM_WORKERS,
        pin_memory=True,
    )
    
    # Initialize fresh model for full training
    foundation_model = AssayTransformer(vocabs)
    foundation_model = _wrap_assay_model(foundation_model)
    if random_encoder:
        _apply_random_encoder_ablation(foundation_model)
        logging.info("Applied random-encoder ablation to foundation model (full backbone re-init).")
    
    # Train on full data (use same hyperparameters, no validation)
    logging.info("Training foundation model on full dataset...")
    _train_foundation_model(
        foundation_model,
        full_loader,
        vocabs,
        shuffle_assay_context=shuffle_assay_context,
        swap_resp_across_batch=swap_resp_across_batch,
        shuffle_resp_curve_phase1=shuffle_resp_curve_phase1,
        zero_dr_assay_ctx=zero_dr_assay_ctx,
    )
    
    # Save foundation model with clear naming
    _save_model(foundation_model, Config.FOUNDATION_MODEL_PATH)
    logging.info(f"Foundation model saved to: {Config.FOUNDATION_MODEL_PATH}")
    
    # Phase 6: CLS for mc_ensemble / branch = best backbone on train+val+test; foundation = full QC (external / deployment)
    logging.info("\n" + "="*80)
    logging.info("PHASE 6: CLS embeddings — assay_backbone_best.pt (splits) + foundation_model.pt (full QC)")
    logging.info("="*80)

    embedding_dir = Config.MODEL_OUTPUT_DIR / "embeddings"
    embedding_dir.mkdir(parents=True, exist_ok=True)

    best_cls_model = _load_best_model(vocabs)
    agg_train, _, curve_train = extract_and_aggregate_cls_embeddings(
        best_cls_model,
        train_loader,
        train_df_frac,
        embedding_dir,
        split_name="train",
    )
    agg_val, _, curve_val = extract_and_aggregate_cls_embeddings(
        best_cls_model,
        val_loader,
        val_df,
        embedding_dir,
        split_name="val",
    )
    agg_test, _, curve_test = extract_and_aggregate_cls_embeddings(
        best_cls_model,
        test_loader,
        test_df,
        embedding_dir,
        split_name="test",
    )
    merged_best = pd.concat([agg_train, agg_val, agg_test], ignore_index=True)
    dup_mask = merged_best.duplicated(subset=["SMILES", "Protocol_name"], keep=False)
    if dup_mask.any():
        logging.warning(
            "Duplicate (SMILES, Protocol_name) when merging best-model CLS across splits: %s rows; keeping first.",
            int(dup_mask.sum()),
        )
    merged_best = merged_best.drop_duplicates(subset=["SMILES", "Protocol_name"], keep="first")
    full_teacher_pkl = embedding_dir / "assay_cls_agg_full.pkl"
    with open(full_teacher_pkl, "wb") as f:
        pickle.dump(merged_best, f)
    logging.info(
        "Saved %s (%s pairs): CLS+dr_tokens from assay_backbone_best.pt for train/val/test (mc_ensemble / branch teacher).",
        full_teacher_pkl,
        f"{len(merged_best):,}",
    )

    merged_curve = pd.concat([curve_train, curve_val, curve_test], ignore_index=True)
    curve_full_pkl = embedding_dir / "assay_cls_curve_full.pkl"
    with open(curve_full_pkl, "wb") as f:
        pickle.dump(merged_curve, f)
    logging.info(
        "Saved %s (%s curve rows): per-replicate CLS+dr_tokens (best backbone, train+val+test).",
        curve_full_pkl,
        f"{len(merged_curve):,}",
    )

    n_full_pairs = df_qc.groupby(["SMILES", "Protocol_name"]).ngroups
    logging.info(
        "\n--- Full QC (foundation): %s rows, %s unique (SMILES, Protocol_name) ---",
        f"{len(df_qc):,}",
        f"{n_full_pairs:,}",
    )
    agg_foundation, _chem_df, curve_foundation = extract_and_aggregate_cls_embeddings(
        foundation_model,
        full_loader,
        df_qc,
        embedding_dir,
        split_name="foundation",
    )
    logging.info(
        "Saved %s (%s pairs): CLS+dr_tokens from foundation_model.pt (external / deployment).",
        embedding_dir / "assay_cls_agg_foundation.pkl",
        f"{len(agg_foundation):,}",
    )
    logging.info(
        "Saved %s (%s curve rows): per-replicate CLS+dr_tokens (foundation, full QC).",
        embedding_dir / "assay_cls_curve_foundation.pkl",
        f"{len(curve_foundation):,}",
    )

    if embedding_cc2_viz:
        logging.info("\n--- CC2-bucket embedding visualization (CLS, seven groups) ---")
        _meth = tuple(m.strip().lower() for m in embedding_methods.split(",") if m.strip())
        run_embedding_cc2_bucket_analysis(
            agg_foundation,
            embedding_dir / "cc2_bucket_embedding",
            max_viz=int(embedding_max_viz),
            methods=_meth if _meth else ("umap", "tsne"),
            random_state=int(getattr(Config, "SEED", 42)),
        )

    logging.info("\n" + "="*80)
    logging.info("Pipeline Complete!")
    logging.info("="*80)
    logging.info("\nSummary:")
    logging.info("- Phase 1: Backbone pre-training (train/val splits)")
    if getattr(Config, "RUN_PROBE_PHASES", False):
        logging.info("- Phases 2-4: Outcome and AC50 probe training/eval (optional)")
    logging.info("- Phase 5: Trained foundation model on 100% of data")
    logging.info(
        "- Phase 6: CLS from best backbone (assay_cls_agg_full.pkl + assay_cls_curve_full.pkl) + "
        "foundation (assay_cls_agg_foundation.pkl + assay_cls_curve_foundation.pkl)"
    )
    logging.info("\n" + "="*80)
    logging.info("SAVED FILES")
    logging.info("="*80)
    logging.info("\nPreprocessing Artifacts:")
    logging.info(f"  • Vocabularies: {artifacts_dir / 'vocabs.pkl'}")
    logging.info(f"  • Normalization stats: {artifacts_dir / 'norm_stats.pkl'}")
    logging.info(f"  • Train/val/test splits: {Config.PKL_PATH}")
    logging.info("\nModels:")
    logging.info(f"  • Validation model (70% train): {Config.BEST_MODEL_PATH}")
    logging.info(f"  • Last epoch model: {Config.LAST_MODEL_PATH}")
    logging.info(f"  • Foundation model (100% data): {Config.FOUNDATION_MODEL_PATH}")
    logging.info("\nEmbeddings & Data:")
    logging.info(f"  • CLS embeddings (best / train-val-test teacher): {embedding_dir / 'assay_cls_agg_full.pkl'}")
    logging.info(f"  • CLS per-curve (best / train-val-test): {embedding_dir / 'assay_cls_curve_full.pkl'}")
    logging.info(f"  • CLS embeddings (foundation / full QC): {embedding_dir / 'assay_cls_agg_foundation.pkl'}")
    logging.info(f"  • CLS per-curve (foundation / full QC): {embedding_dir / 'assay_cls_curve_foundation.pkl'}")
    logging.info(f"  • Chemical table: {embedding_dir / 'chem_table.csv'}")
    if embedding_cc2_viz:
        logging.info(f"  • CC2-bucket UMAP/t-SNE: {embedding_dir / 'cc2_bucket_embedding'}")
    logging.info("\n" + "="*80)
    logging.info("USAGE GUIDE")
    logging.info("="*80)
    logging.info("\nFor Paper:")
    logging.info("  → Report validation metrics from assay_backbone_best.pt")
    logging.info("  → Cite train/val/test split (70/15/15)")
    logging.info("\nFor Deployment/Next Model:")
    logging.info("  → Use foundation_model.pt")
    logging.info("  → Tox21 / val+test teacher: assay_cls_agg_full.pkl (from assay_backbone_best.pt)")
    logging.info("  → External / full-QC assay space: assay_cls_agg_foundation.pkl + foundation_model.pt")
    logging.info("  → Use vocabs.pkl and norm_stats.pkl for inference on new data")

def _load_best_model(vocabs: Dict[str, Dict[str, int]]) -> nn.Module:
    """Load best pre-trained model."""
    state = torch.load(Config.BEST_MODEL_PATH, map_location=Config.DEVICE)
    configure_assay_backbone_from_checkpoint_state(state)
    base_model = AssayTransformer(vocabs)
    incompat = base_model.load_state_dict(state, strict=False)
    miss = getattr(incompat, "missing_keys", None)
    unexp = getattr(incompat, "unexpected_keys", None)
    if miss:
        logging.warning(
            "load_state_dict missing keys (%d, showing first 20): %s",
            len(miss),
            miss[:20],
        )
    if unexp:
        logging.warning(
            "load_state_dict unexpected keys (%d, showing first 20): %s",
            len(unexp),
            unexp[:20],
        )
    return _wrap_assay_model(base_model)


def _train_foundation_model(
    model: nn.Module,
    train_loader: DataLoader,
    vocabs: Dict[str, Dict[str, int]],
    *,
    shuffle_assay_context: bool = False,
    swap_resp_across_batch: bool = False,
    shuffle_resp_curve_phase1: bool = False,
    zero_dr_assay_ctx: bool = False,
) -> None:
    """
    Train foundation model on full dataset without validation.
    Uses same hyperparameters as the validated model.

    Masked MSE: ``resp_norm_target`` is the original per-dose curve (before swap / permutation);
    the forward may see corrupted ``resp_norm``. Outcome loss is always kept active.
    Omitting assay context on DR tokens uses ``Config.ASSAY_ZERO_DR_ASSAY_CTX``.

    Args:
        model: Model to train
        train_loader: DataLoader with full dataset
        vocabs: Vocabulary dictionaries
        shuffle_assay_context: permute assay ``cat_idxs`` across the batch (training only).
        swap_resp_across_batch: permute DR rows across the batch (training only).
        shuffle_resp_curve_phase1: shuffle ``resp_norm`` within each row (training only).
        zero_dr_assay_ctx: mirrors ``main()`` / CLI for documentation; effective control is
            ``Config.ASSAY_ZERO_DR_ASSAY_CTX`` on the built ``AssayTransformer``. Not forwarded.
    """
    _ = zero_dr_assay_ctx
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=Config.LR,
        weight_decay=Config.WEIGHT_DECAY
    )

    mse_loss = nn.MSELoss(reduction="mean")

    ao_vocab = vocabs["Assay_outcome"]
    class_weights = torch.ones(len(ao_vocab), dtype=torch.float32)
    if "agonist" in ao_vocab:
        class_weights[ao_vocab["agonist"]] = Config.AGONIST_WEIGHT
    if "antagonist" in ao_vocab:
        class_weights[ao_vocab["antagonist"]] = Config.ANTAGONIST_WEIGHT
    class_weights = class_weights.to(Config.DEVICE)
    outcome_loss_fn = FocalLoss(alpha=class_weights, gamma=Config.FOCAL_GAMMA)

    for epoch in range(1, Config.EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_masked = 0

        for step, batch in enumerate(train_loader, start=1):
            cat_idxs = batch["cat_idxs"].to(Config.DEVICE)
            if shuffle_assay_context:
                cat_idxs = _shuffle_cat_idxs_across_batch(cat_idxs)
            log_dose = batch["log_dose"].to(Config.DEVICE)
            resp_norm = batch["resp_norm"].to(Config.DEVICE)
            resp_valid_mask = batch["resp_valid_mask"].to(Config.DEVICE)
            assay_outcome_true = batch["assay_outcome_idx"].to(Config.DEVICE)
            ac50_log = batch["ac50_log"].to(Config.DEVICE)
            curve_class2_true = batch["curve_class2"].to(Config.DEVICE)

            if swap_resp_across_batch:
                resp_norm_target = resp_norm.clone()
                resp_valid_mask_target = resp_valid_mask.clone()
                resp_norm, resp_valid_mask, log_dose = _swap_resp_across_batch(
                    resp_norm, resp_valid_mask, log_dose
                )
            else:
                resp_norm_target = resp_norm
                resp_valid_mask_target = resp_valid_mask

            if shuffle_resp_curve_phase1:
                resp_norm = _shuffle_resp_norm_within_curve(resp_norm, resp_valid_mask)

            mask_positions = make_mask_positions(resp_valid_mask_target)
            mask = mask_positions & resp_valid_mask_target

            if not mask.any():
                continue

            allowed_cc2 = ALLOWED_CURVE_CLASS2_FOR_AGG
            cc2_vals = curve_class2_true.cpu().tolist()
            cc2_allowed = torch.tensor(
                [float(x) in allowed_cc2 for x in cc2_vals],
                device=Config.DEVICE,
                dtype=torch.bool,
            )

            optimizer.zero_grad()
            pred, cls_out, _, _, assay_out_logits, assay_out_logits_dr, ac50_pred_dr = model(
                cat_idxs, log_dose, resp_norm, resp_valid_mask,
                mask_positions, return_aux=True,
                smiles_list=batch["SMILES"],
            )

            masked_loss = mse_loss(pred[mask], resp_norm_target[mask])

            outcome_labels = assay_outcome_true
            valid_outcome = (assay_outcome_true >= 0) & cc2_allowed

            if valid_outcome.any():
                outcome_loss = outcome_loss_fn(
                    assay_out_logits[valid_outcome],
                    outcome_labels[valid_outcome]
                )
            else:
                outcome_loss = 0.0

            loss = masked_loss + Config.LAMBDA * outcome_loss
            dr_outcome_weight = getattr(Config, "ASSAY_DR_OUTCOME_WEIGHT", 0.0)
            if dr_outcome_weight > 0 and assay_out_logits_dr is not None and valid_outcome.any():
                loss = loss + dr_outcome_weight * outcome_loss_fn(
                    assay_out_logits_dr[valid_outcome],
                    outcome_labels[valid_outcome]
                )
            dr_ac50_weight = getattr(Config, "ASSAY_DR_AC50_WEIGHT", 0.0)
            if dr_ac50_weight > 0 and ac50_pred_dr is not None:
                valid_ac50 = ~torch.isnan(ac50_log) & cc2_allowed
                if valid_ac50.any():
                    loss = loss + dr_ac50_weight * mse_loss(ac50_pred_dr[valid_ac50], ac50_log[valid_ac50])
            loss.backward()
            optimizer.step()

            n_mask = mask.sum().item()
            total_loss += masked_loss.item() * n_mask
            total_masked += n_mask

            if step % 1000 == 0 or step == 1:
                logging.info(f"Epoch {epoch}/{Config.EPOCHS} | "
                      f"Batch {step}/{len(train_loader)} | "
                      f"Loss {loss.item():.4f}")

        train_mse = total_loss / max(1, total_masked)
        logging.info(f"Epoch {epoch} - Foundation model train MSE: {train_mse:.4f}")


def _parse_ablation_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train AssayTransformer backbone (masked DR + outcome). Optional paths, USE_CC2, and ablations."
    )
    p.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default=None,
        metavar="DIR",
        help="Root result directory. Checkpoints and logs go under DIR/assay_backbone/ (default: Config.RESULT_DIR in model.py).",
    )
    p.add_argument(
        "--use-cc2",
        choices=["strict", "loose"],
        default=None,
        help="Curve_class2 whitelist for supervised outcome masking (default: from config.ProtocolConfig at import, else loose).",
    )
    p.add_argument(
        "--random-encoder",
        action="store_true",
        help=(
            "Re-init all backbone weights after construction (same role as USE_RANDOM_CHEMBERTA in mc_ensemble)."
        ),
    )
    p.add_argument(
        "--shuffle-assay-context",
        action="store_true",
        help="Within each training batch, permute assay cat_idxs so protocol/metadata does not match the curve (training only; same role as USE_SHUFFLE_DR_PROTOCOL in mc_ensemble).",
    )
    p.add_argument(
        "--shuffle-resp-curve-phase1",
        action="store_true",
        dest="shuffle_resp_curve_phase1",
        help=(
            "Phase 1 + foundation: shuffle resp_norm within each row (dose grid unchanged) "
            "during both training and validation. Outcome loss is kept active. "
            "Tests whether dose-response ordering is necessary for learning useful representations."
        ),
    )
    p.add_argument(
        "--swap-resp-across-batch",
        action="store_true",
        help="Phase 1 + foundation only: permute resp_norm, log_dose, resp_valid_mask across batch rows; cat_idxs and labels unchanged. Probes use unswapped data.",
    )
    p.add_argument(
        "--zero-dr-assay-ctx",
        action="store_true",
        dest="zero_dr_assay_ctx",
        help="Before building backbones: set Config.ASSAY_ZERO_DR_ASSAY_CTX so DR tokens omit assay_ctx (dose+response only); CLS unchanged. Same architecture for val/probes in this run.",
    )
    p.add_argument(
        "--shuffle-resp-curve-testdata",
        action="store_true",
        dest="shuffle_resp_curve_testdata",
        help=(
            "Probe phase only: after normal test evaluation (Phase 2a), re-evaluate the "
            "trained probe on test curves with resp_norm shuffled within each row (Phase 2b). "
            "Backbone and probe are trained on clean data; only the test input is corrupted. "
            "The drop vs. clean test measures how much the backbone encodes dose-response "
            "ordering vs. response value distribution. Results written to a separate file. "
            "Requires RUN_PROBE_PHASES=True."
        ),
    )
    p.add_argument(
        "--no-aux-supervision",
        action="store_true",
        dest="no_aux_supervision",
        help=(
            "Phase 1 + foundation only: zero the auxiliary outcome and AC50 loss "
            "weights (Config.LAMBDA, Config.ASSAY_DR_OUTCOME_WEIGHT, "
            "Config.ASSAY_DR_AC50_WEIGHT) so pretraining optimises masked-response "
            "reconstruction alone. Yields a self-supervised backbone with no overlap "
            "between pretraining supervision and Phase 2-3 probe tasks. Probes are "
            "unaffected (frozen backbone, fresh heads, separate loss)."
        ),
    )
    p.add_argument(
        "--embedding-cc2-viz",
        action="store_true",
        help="After CLS extraction, UMAP/t-SNE with 7 CC2 buckets: pos/neg HQ, pos/neg ext, +3, -3, flat +4 (no -4).",
    )
    p.add_argument(
        "--embedding-max-viz",
        type=int,
        default=8000,
        metavar="N",
        help="Max points for CC2-bucket 2D plots (stratified subsample per bucket).",
    )
    p.add_argument(
        "--embedding-methods",
        type=str,
        default="umap,tsne",
        help="Comma-separated: umap, tsne (UMAP skipped if umap-learn not installed).",
    )
    return p.parse_args()


if __name__ == "__main__":
    _args = _parse_ablation_args()
    _out = Path(_args.output_dir).expanduser().resolve() if _args.output_dir else None
    main(
        output_dir=_out,
        use_cc2=_args.use_cc2,
        random_encoder=bool(_args.random_encoder),
        shuffle_assay_context=bool(_args.shuffle_assay_context),
        swap_resp_across_batch=bool(_args.swap_resp_across_batch),
        shuffle_resp_curve_phase1=bool(_args.shuffle_resp_curve_phase1),
        zero_dr_assay_ctx=bool(_args.zero_dr_assay_ctx),
        shuffle_resp_curve_testdata=bool(_args.shuffle_resp_curve_testdata),
        no_aux_supervision=bool(_args.no_aux_supervision),
        embedding_cc2_viz=bool(_args.embedding_cc2_viz),
        embedding_max_viz=int(_args.embedding_max_viz),
        embedding_methods=str(_args.embedding_methods),
    )


