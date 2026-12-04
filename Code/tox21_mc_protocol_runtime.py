"""
Tox21 protocol MC **runtime library** (ChemBERTa teacher + mean-pool student, balanced pooling, labels).

This module was formerly ``mc_ensemble_bi_ema_multiHeadTeacher_meanpoolStudent.py``. It is imported by
``mc_ensemble_branch_meanpoolStudent_claude.py`` as ``mc`` for shared datasets, distillation, pooling, and
branch-label helpers. The **default Monte Carlo entry point** is the branch script (see ``main_mc.py``).

Flat 4-class outcome (inactive, agonist, antagonist, cytotoxic) + AC50; labels use ``collapse_outcome`` +
``aggregate_curves_allowed_cc2`` (no inconclusive class; inconclusive → unknown, ignored).

Architecture (joint student path):
1. ``TEACHER_TYPE=bi``: bidirectional cross-attention over ChemBERTa token grid C and DR token grid D (cached embedding per pair). ``mean``: pooled concat(mean(C),mean(D)) only.
2. Mean-pool student: ``z_student(chem, protocol)`` distilled toward teacher embedding.
3. Outcome: 4-class head + AC50; ``L = L_outcome + AC50_LOSS_WEIGHT * L_ac50``.

Monte Carlo and data pipeline align with ``model.py`` QC and ``splits.pk`` conventions.
"""
# Environment: thread caps and HF tokenizers (do not override if the user/slurm already set these).
import os

if "OMP_NUM_THREADS" not in os.environ:
    os.environ["OMP_NUM_THREADS"] = "16"
if "MKL_NUM_THREADS" not in os.environ:
    os.environ["MKL_NUM_THREADS"] = "16"
if "TOKENIZERS_PARALLELISM" not in os.environ:
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ChemBERTa / HF models: use local hub cache only (no live downloads on compute nodes).
from hf_cache import from_pretrained_local, load_chemberta_pair, prefer_local_hf_cache

prefer_local_hf_cache()

import math
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
from torch.utils.data import Dataset, DataLoader, Subset
from torch.utils.data.distributed import DistributedSampler
import torch.nn.functional as F

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from tqdm import tqdm
from collections import Counter, defaultdict
import contextlib
import copy
import hashlib
import io
import shutil
import sys

# Version-compatible imports (prefer torch.amp for device-agnostic API)
import logging
try:
    from torch.amp import autocast as amp_autocast, GradScaler as amp_GradScaler
    def get_autocast():
        return amp_autocast(device_type='cuda')
    def get_autocast_disabled():
        return amp_autocast(device_type='cuda', enabled=False)
    def get_scaler():
        return amp_GradScaler('cuda')
except ImportError:
    from torch.cuda.amp import autocast as amp_autocast, GradScaler as amp_GradScaler
    def get_autocast():
        return amp_autocast()
    def get_autocast_disabled():
        return amp_autocast(enabled=False)
    def get_scaler():
        return amp_GradScaler()

from transformers import AutoConfig, AutoTokenizer, AutoModel


def _is_main_process():
    """True if single process or DDP rank 0 (for logging/saving only on one process).
    Uses torch.distributed when initialized so logging is correct under torchrun even if DDP flag is set later."""
    try:
        import torch.distributed as dist
        if not dist.is_initialized():
            return True
        return dist.get_rank() == 0
    except Exception:
        return True


from destroy_chemberta import destroy_chemberta, reset_and_freeze_protocol_embedding
from shuffle_dr_tokens import shuffle_dr_and_protocol_in_batch
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

# Single source of config (teacher type and RESULT_DIR set by main_mc via apply_teacher_type)
from config import (
    ProtocolConfig,
    apply_teacher_type,
    set_seed,
    make_train_dataloader_repro_kwargs,
    OUTCOME_CANONICAL_ORDER,
    log_core_knobs,
)
import model as _assay_model


def _qc_magnitude_values() -> tuple[int, ...]:
    mags: list[int] = [1, 2, 3, 4]
    if bool(getattr(_assay_model.Config, "ALLOW_CC2_MAGNITUDE_5", False)):
        mags.append(5)
    return tuple(mags)


def qc_magnitude_valid_only(df: pd.DataFrame, min_valid_points: int = 12) -> pd.DataFrame:
    """Magnitude in {1, 2, 3, 4} (and 5 when ALLOW_CC2_MAGNITUDE_5) and ≥ ``min_valid_points`` responses.

    Does **not** apply the allowed ``Curve_class2`` whitelist (use :func:`split_by_allowed_curve_class2` next).
    """
    df = df.copy()
    df["Curve_class2"] = pd.to_numeric(df["Curve_class2"], errors="coerce")
    cc2_magnitude_floor = np.floor(np.abs(np.asarray(df["Curve_class2"].values, dtype=float)))
    mask_cc = np.isin(cc2_magnitude_floor, list(_qc_magnitude_values()))
    resp_cols = [f"DATA{i}" for i in range(15)]
    for col in resp_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    n_valid_resp = df[resp_cols].notna().sum(axis=1).values
    mask_valid = n_valid_resp >= min_valid_points
    mask_keep = mask_cc & mask_valid
    df_qc = df[mask_keep].reset_index(drop=True)
    logging.info(
        f"QC filtering (magnitude + valid responses only): {len(df):,} → {len(df_qc):,} curves "
        f"({len(df) - len(df_qc):,} removed)"
    )
    return df_qc


def split_by_allowed_curve_class2(
    df: pd.DataFrame,
    allowed=None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split replicate-level rows into whitelist ``Curve_class2`` vs disallowed (incl. NaN CC2).

    Disallowed rows are excluded from training aggregation but can be evaluated separately
    (see :func:`load_and_prepare_data` ``dropped_cc2_curve_df``).
    """
    if allowed is None:
        allowed = ALLOWED_CURVE_CLASS2_FOR_AGG
    allowed_f = frozenset(allowed)
    if "Curve_class2" not in df.columns:
        logging.warning("Curve_class2 not in dataframe; disallowed split empty.")
        return df.copy().reset_index(drop=True), pd.DataFrame()
    df = df.copy()
    df["Curve_class2"] = pd.to_numeric(df["Curve_class2"], errors="coerce")
    cc = df["Curve_class2"].to_numpy(dtype=np.float64)
    mask_ok = np.zeros(len(cc), dtype=bool)
    for v in allowed_f:
        mask_ok |= np.isclose(cc, float(v), rtol=0, atol=1e-5)
    df_allowed = df.loc[mask_ok].reset_index(drop=True)
    df_disallowed = df.loc[~mask_ok].reset_index(drop=True)
    n_dis = len(df_disallowed)
    if n_dis > 0:
        logging.info(
            "Curve_class2 whitelist split: %s rows in allowed set, %s rows disallowed (held out for optional eval).",
            f"{len(df_allowed):,}",
            f"{n_dis:,}",
        )
    return df_allowed, df_disallowed


def filter_qc(df: pd.DataFrame, min_valid_points: int = 12) -> pd.DataFrame:
    """Apply quality control filters to the dataset (aligned with model.py / bi_ema).
    Keeps curves with Curve_class2 magnitude in {1, 2, 3, 4} and at least min_valid_points
    non-missing responses; then restricts to ALLOWED_CURVE_CLASS2_FOR_AGG (magnitudes 1, 2, 4).
    """
    df_pre = qc_magnitude_valid_only(df, min_valid_points=min_valid_points)
    df_allowed, _disallowed = split_by_allowed_curve_class2(df_pre)
    return df_allowed

def enforce_curve_class_consistency(df):
    """
    Fix Tox21 data inconsistencies - conservative approach.
    Uses magnitude of Curve_class2 only for rule 1; negative CC2 is allowed (Tox21).

    Default: CC2 magnitude 4 → Assay_outcome 'inactive', AC50 nan.

    If ProtocolConfig.STRICT_INACTIVE_REPLICATE_QC: inactive only when CC2 mag 4 AND assay is
    already 'inactive'; otherwise inconclusive (→ unknown). Inactive assay without CC4 → inconclusive.
    All CC2 magnitude-4 rows get AC50=NaN (flat curves have no valid AC50).
    Mirrors model.enforce_curve_class_consistency (keep flags in sync with model.Config).

    After inactive/CC4 rules, ``model.apply_curve_class_sign_outcome_qc``: agonist + Curve_class2<0
    or antagonist + Curve_class2>0 → inconclusive, AC50 nan (mirrors model.py).
    """
    df = df.copy()

    df["Curve_class2"] = pd.to_numeric(df["Curve_class2"], errors="coerce")
    if "AC50" in df.columns:
        df["AC50"] = pd.to_numeric(df["AC50"], errors="coerce")
    cc2_magnitude_floor = np.floor(np.abs(df["Curve_class2"].values))
    mask_cc4 = cc2_magnitude_floor == 4

    strict = bool(getattr(ProtocolConfig, "STRICT_INACTIVE_REPLICATE_QC", False))
    if not strict and getattr(_assay_model.Config, "STRICT_INACTIVE_REPLICATE_QC", False):
        strict = True

    if "Assay_outcome" not in df.columns:
        if not strict and mask_cc4.any():
            n_cc4 = int(mask_cc4.sum())
            logging.info(
                f"Enforcing consistency for {n_cc4:,} Curve_class2 magnitude-4 curves "
                "(Assay_outcome='inactive', AC50=nan); no Assay_outcome column for strict QC."
            )
            df.loc[mask_cc4, "Assay_outcome"] = "inactive"
        return _assay_model.clear_ac50_for_flat_curve_class2(df)

    is_inactive_assay = df["Assay_outcome"].apply(
        lambda x: False if pd.isna(x) else str(x).strip().lower() == "inactive"
    )

    if strict:
        n_cc4 = int(mask_cc4.sum())
        valid_inactive = mask_cc4 & is_inactive_assay
        n_valid = int(valid_inactive.sum())
        cc4_not_inactive = mask_cc4 & ~is_inactive_assay
        inactive_not_cc4 = ~mask_cc4 & is_inactive_assay
        logging.info(
            "STRICT_INACTIVE_REPLICATE_QC: CC2 mag-4 rows=%s; trusted inactive (CC4+inactive assay)=%s; "
            "CC4→inconclusive (assay not inactive)=%s; inactive assay→inconclusive (not CC4)=%s",
            n_cc4,
            n_valid,
            int(cc4_not_inactive.sum()),
            int(inactive_not_cc4.sum()),
        )
        df.loc[cc4_not_inactive, "Assay_outcome"] = "inconclusive"
        df.loc[inactive_not_cc4, "Assay_outcome"] = "inconclusive"
        _assay_model.apply_curve_class_sign_outcome_qc(df)
        return _assay_model.clear_ac50_for_flat_curve_class2(df)

    if mask_cc4.any():
        n_cc4 = int(mask_cc4.sum())
        logging.info(
            f"Enforcing consistency for {n_cc4:,} Curve_class2 magnitude-4 curves "
            "(Assay_outcome='inactive', AC50=nan)"
        )
        df.loc[mask_cc4, "Assay_outcome"] = "inactive"

    if not mask_cc4.any():
        _assay_model.apply_curve_class_sign_outcome_qc(df)
        return _assay_model.clear_ac50_for_flat_curve_class2(df)

    _assay_model.apply_curve_class_sign_outcome_qc(df)
    return _assay_model.clear_ac50_for_flat_curve_class2(df)

def load_and_prepare_data(teacher_cls_df):
    """Load and prepare dose-response data with train/val/test splits.
    Curve-level QC matches model.py. **SMILES splits are resolved on the full QC dataframe before
    the teacher filter** — same order as bi_ema / model.py — so train/val/test SMILES match
    `splits.pk` / `grouped_split_by_smiles`.

    Returns a fifth dataframe ``dropped_cc2_curve_df``: one row per (SMILES, Protocol_name) for replicates whose
    ``Curve_class2`` is **outside** ``ALLOWED_CURVE_CLASS2_FOR_AGG``, after the same QC/enforcement as training data
    and curve-level aggregation via :func:`aggregate_curves`. Empty if there are no such pairs with teacher CLS.
    Used by the branch runner as an optional held-out eval set (predictions match val/test; observed outcomes are
    aggregated Assay_outcome / ``outcome_collapsed`` for comparison).
    """
    if not ProtocolConfig.COMBINED_DATA_PATH.exists():
        raise FileNotFoundError(f"Data file not found: {ProtocolConfig.COMBINED_DATA_PATH}")
    logging.info("Loading combined.txt...")
    df_raw = pd.read_csv(
        ProtocolConfig.COMBINED_DATA_PATH,
        sep="\t",
        na_values=["Unknown"],
        keep_default_na=True,
        low_memory=False,
    )
    if "SMILES" not in df_raw.columns:
        chem_df = pd.read_csv(ProtocolConfig.CHEM_TABLE_PATH)
        df_raw = df_raw.merge(chem_df[["Tox21_id", "SMILES"]], on="Tox21_id", how="left")

    # Drop dual-Mode (agonist and antagonist) protocols before QC / branch filtering.
    df_raw = drop_dual_mode_mech_protocols(df_raw)

    # Magnitude + valid responses; then split allowed vs disallowed Curve_class2 before training whitelist.
    # Branch-aware split: mech Mode×sign (agonist keep CC2>=0; antagonist keep CC2<0 or inactive 4)
    # and optional ±5 on mech/non-mech when ALLOW_CC2_MAGNITUDE_5_IN_MECH_AGG is on.
    df_pre = qc_magnitude_valid_only(df_raw, min_valid_points=ProtocolConfig.MIN_VALID_POINTS)
    df_pre = enforce_curve_class_consistency(df_pre)
    df_allowed, df_disallowed = split_by_branch_allowed_curve_class2(df_pre)
    df = df_allowed
    df = _assay_model.ensure_is_ratio(df)
    before = len(df)
    df = df[df["SMILES"].notna()].copy()
    df["SMILES"] = df["SMILES"].astype(str).str.strip()
    after = len(df)
    if before > after:
        logging.info(f"Dropped {before - after} rows with missing SMILES")

    ac50_num = pd.to_numeric(df["AC50"], errors="coerce")
    df.loc[ac50_num == 0.0, "AC50"] = np.nan
    ac50_num = pd.to_numeric(df["AC50"], errors="coerce")
    df["ac50_log"] = np.where(ac50_num > 0, np.log10(ac50_num), np.nan)

    if "Assay_outcome" in df.columns:
        logging.info("Label counts after QC + Curve_class2 filter (before teacher/SMILES filtering):")
        for label, count in df["Assay_outcome"].value_counts().sort_index().items():
            logging.info(f"  {label}: {count:,}")

    if "Assay_outcome" in df.columns:
        df["outcome_collapsed"] = df["Assay_outcome"].apply(collapse_outcome)
        logging.info(
            "Collapsed outcome counts (curve-level, one row per replicate) after QC + Curve_class2 filter (before teacher/SMILES filtering):"
        )
        for label, count in df["outcome_collapsed"].value_counts().sort_index().items():
            logging.info(f"  {label}: {count:,}")

    splits_pkl = Path(ProtocolConfig.ASSAY_BACKBONE_DIR) / "PKLs" / "splits.pk"
    train_smiles = val_smiles = test_smiles = None
    if splits_pkl.exists():
        try:
            with open(splits_pkl, "rb") as f:
                splits = pickle.load(f)
            train_smiles = {str(s).strip() for s in splits.get("train_smiles", [])}
            val_smiles = {str(s).strip() for s in splits.get("val_smiles", [])}
            test_smiles = {str(s).strip() for s in splits.get("test_smiles", [])}
            in_any = df["SMILES"].astype(str).str.strip().isin(train_smiles | val_smiles | test_smiles).sum()
            logging.info(
                f"Using splits from model.py: {splits_pkl} (train={len(train_smiles):,}, val={len(val_smiles):,}, "
                f"test={len(test_smiles):,} SMILES; {in_any:,} QC rows land in those splits)"
            )
        except Exception as e:
            logging.warning(f"Could not load splits from {splits_pkl}: {e}. Will use model.grouped_split_by_smiles.")
            train_smiles = val_smiles = test_smiles = None
    if train_smiles is None:
        logging.info(
            "Calling model.grouped_split_by_smiles (stratified 70/15/15, same as model.py main) — "
            "NOT a random shuffle. Writes splits.pk under model Config if configured."
        )
        tr, va, te = _assay_model.grouped_split_by_smiles(df)
        train_smiles = set(tr["SMILES"].astype(str).str.strip())
        val_smiles = set(va["SMILES"].astype(str).str.strip())
        test_smiles = set(te["SMILES"].astype(str).str.strip())

    n_antagonist_curves_before = 0
    if "Assay_outcome" in df.columns:
        ao = df["Assay_outcome"].astype(str).str.strip().str.lower()
        n_antagonist_curves_before = ao.str.contains("antagonist", na=False).sum()
        n_pairs_before = df.groupby(["SMILES", "Protocol_name"]).ngroups
        logging.info(
            f"Before teacher filter: {len(df):,} rows, {n_antagonist_curves_before:,} rows with Assay_outcome containing 'antagonist', {n_pairs_before:,} unique (SMILES, Protocol)"
        )

    logging.info(f"\nFiltering to samples with teacher CLS embeddings...")
    before_filter = len(df)
    teacher_smiles = teacher_cls_df["SMILES"].astype(str).str.strip()
    teacher_proto = teacher_cls_df["Protocol_name"].astype(str).str.strip()
    cls_pairs = set(zip(teacher_smiles, teacher_proto))
    logging.info(f"Teacher pkl has {len(cls_pairs):,} (SMILES, Protocol_name) pairs")

    # Disallowed Curve_class2 (whitelist holdout): same preprocessing as training replicates, teacher filter, then
    # aggregate_curves so observed outcomes are consensus/plurality of Assay_outcome on non-whitelist CC2 only.
    dropped_cc2_curve_df = pd.DataFrame()
    if len(df_disallowed) > 0:
        dd = df_disallowed.copy()
        dd = _assay_model.ensure_is_ratio(dd)
        before_dd = len(dd)
        dd = dd[dd["SMILES"].notna()].copy()
        dd["SMILES"] = dd["SMILES"].astype(str).str.strip()
        if before_dd > len(dd):
            logging.info("Disallowed CC2 branch: dropped %s rows with missing SMILES.", f"{before_dd - len(dd):,}")
        ac50_d = pd.to_numeric(dd["AC50"], errors="coerce")
        dd.loc[ac50_d == 0.0, "AC50"] = np.nan
        ac50_d = pd.to_numeric(dd["AC50"], errors="coerce")
        dd["ac50_log"] = np.where(ac50_d > 0, np.log10(ac50_d), np.nan)
        if "Assay_outcome" in dd.columns:
            dd["outcome_collapsed"] = dd["Assay_outcome"].apply(collapse_outcome)
        dd["_smiles_norm"] = dd["SMILES"].astype(str).str.strip()
        dd["_proto_norm"] = dd["Protocol_name"].astype(str).str.strip()
        dd["_has_cls"] = [p in cls_pairs for p in zip(dd["_smiles_norm"], dd["_proto_norm"])]
        dd = dd[dd["_has_cls"]].drop(columns=["_has_cls", "_smiles_norm", "_proto_norm"]).copy()
        if len(dd) > 0:
            dropped_cc2_curve_df = aggregate_curves(dd)
            logging.info(
                "Disallowed Curve_class2 eval pool: %s aggregated (SMILES, Protocol) curves with teacher CLS "
                "(observed outcomes from replicate-level Assay_outcome aggregation).",
                f"{len(dropped_cc2_curve_df):,}",
            )
        else:
            logging.info("Disallowed Curve_class2: no rows left after teacher CLS filter (empty eval pool).")

    df["_smiles_norm"] = df["SMILES"].astype(str).str.strip()
    df["_proto_norm"] = df["Protocol_name"].astype(str).str.strip()
    df["_has_cls"] = [p in cls_pairs for p in zip(df["_smiles_norm"], df["_proto_norm"])]
    df = df[df["_has_cls"]].drop(columns=["_has_cls", "_smiles_norm", "_proto_norm"]).copy()
    after_filter = len(df)
    n_removed = before_filter - after_filter
    if n_removed > 0:
        logging.info(f"Filtered: {before_filter:,} → {after_filter:,} rows ({n_removed:,} removed without CLS)")
    else:
        logging.info(f"All {after_filter:,} rows have teacher CLS (no rows removed)")
    if "Assay_outcome" in df.columns and after_filter > 0:
        ao_af = df["Assay_outcome"].astype(str).str.strip().str.lower()
        n_antagonist_curves_after = ao_af.str.contains("antagonist", na=False).sum()
        n_pairs_after = df.groupby(["SMILES", "Protocol_name"]).ngroups
        logging.info(
            f"After teacher filter: {len(df):,} rows, {n_antagonist_curves_after:,} rows with Assay_outcome containing 'antagonist', {n_pairs_after:,} unique (SMILES, Protocol)"
        )
        if n_antagonist_curves_before > 0 and n_antagonist_curves_after < 0.1 * n_antagonist_curves_before:
            logging.warning(
                "Most antagonist curves were dropped by the teacher filter. The teacher pkl likely has a different "
                "set of (SMILES, Protocol) than your data. Re-run model.py with the same data path and "
                "RANDOM_TRAINING=1.0, then use that assay_cls_agg_full.pkl here."
            )

    df_smiles = df["SMILES"].astype(str).str.strip()
    train_df = df[df_smiles.isin(train_smiles)].copy()
    val_df = df[df_smiles.isin(val_smiles)].copy()
    test_df = df[df_smiles.isin(test_smiles)].copy()

    logging.info(f"Splits: train={len(train_df):,}, val={len(val_df):,}, test={len(test_df):,}")

    return train_df, val_df, test_df, df, dropped_cc2_curve_df


def load_protocol_cls_teacher() -> pd.DataFrame:
    """Load per-(chem, protocol) teacher CLS and dr_tokens (for bidirectional teacher)."""
    if not ProtocolConfig.ASSAY_CLS_PATH.exists():
        raise FileNotFoundError(f"Teacher file not found: {ProtocolConfig.ASSAY_CLS_PATH}")
    
    with open(ProtocolConfig.ASSAY_CLS_PATH, "rb") as f:
        assay_data = pickle.load(f)
    
    df = assay_data if isinstance(assay_data, pd.DataFrame) else pd.DataFrame(assay_data)
    teacher_type = getattr(ProtocolConfig, "TEACHER_TYPE", "bi")
    require_dr = teacher_type not in ("cls", "none", "chemberta")
    if require_dr and "dr_tokens" not in df.columns:
        raise ValueError(
            "Teacher pkl must contain 'dr_tokens' (from model.py with dose-response tokens). "
            "Re-run model.py extraction to produce assay_cls_agg_*.pkl with CLS and dr_tokens."
        )
    if "dr_valid_mask" not in df.columns:
        logging.warning("Teacher pkl missing 'dr_valid_mask'; chemical will attend to all 15 dose positions.")
    if "Tox21_id" not in df.columns and "SMILES" in df.columns:
        chem_path = ProtocolConfig.CHEM_TABLE_PATH
        if chem_path.exists():
            chem_df = pd.read_csv(chem_path)
            if "Tox21_id" in chem_df.columns and "SMILES" in chem_df.columns:
                df = df.merge(
                    chem_df[["SMILES", "Tox21_id"]].drop_duplicates("SMILES"),
                    on="SMILES",
                    how="left",
                )
                logging.info(f"Merged Tox21_id from {chem_path}")
        if "Tox21_id" not in df.columns or df["Tox21_id"].isna().all():
            raise ValueError(
                "Teacher pkl has no Tox21_id and merge from chem table failed. "
                f"Ensure {ProtocolConfig.CHEM_TABLE_PATH} exists with columns SMILES, Tox21_id, "
                "or re-save assay_cls_agg_full.pkl with Tox21_id included."
            )
    
    logging.info(f"Loaded {len(df)} (chemical, protocol) teacher embeddings (CLS + dr_tokens)")
    return df


# Assay metadata columns (same order as model.AssayDataset / DoseResponseTransformer categorical idxs 1–5).
ASSAY_METADATA_COLS = ("Target_category", "Cell_type", "Mode", "Technology", "is_ratio")


class ProtocolSpecificDataset(Dataset):
    """Dataset for protocol-specific distillation and outcome prediction."""

    def __init__(self, df, teacher_cls_df, protocol_to_idx, metadata_vocabs: Optional[Dict[str, Dict[str, int]]] = None):
        # Match on (SMILES, Protocol_name); teacher pkl is keyed by these (one row per compound+protocol)
        teacher_cols = ["SMILES", "Protocol_name", "CLS", "dr_tokens"]
        if "dr_valid_mask" in teacher_cls_df.columns:
            teacher_cols.append("dr_valid_mask")
        merge_cols = [c for c in teacher_cols if c in teacher_cls_df.columns]
        merged = df.merge(
            teacher_cls_df[merge_cols],
            on=["SMILES", "Protocol_name"],
            how="left",
        )
        missing_cls = merged["CLS"].isna().sum()
        has_dr = "dr_tokens" in merged.columns
        has_dr_mask = "dr_valid_mask" in merged.columns
        missing_dr = merged["dr_tokens"].isna().sum() if has_dr else 0
        if missing_cls > 0:
            logging.warning(f"  ⚠️  {missing_cls:,} rows missing CLS (will be dropped)")
        if has_dr and missing_dr > 0:
            logging.warning(f"  ⚠️  {missing_dr:,} rows missing dr_tokens (will be dropped)")
        keep = merged["CLS"].notna()
        if has_dr:
            keep = keep & merged["dr_tokens"].notna()
        if has_dr_mask:
            keep = keep & merged["dr_valid_mask"].notna()
        merged = merged[keep].reset_index(drop=True)
        self.df = merged
        self.protocol_to_idx = protocol_to_idx
        self.metadata_vocabs = metadata_vocabs
        self._assay_model = None
        if metadata_vocabs is not None:
            import model as _assay_model_mod

            self._assay_model = _assay_model_mod
            for c in ASSAY_METADATA_COLS:
                if c not in metadata_vocabs:
                    raise ValueError(f"metadata_vocabs missing required column {c!r}")
        logging.info(
            f"Dataset: {len(self.df):,} (chemical, protocol) pairs with teacher CLS + dr_tokens"
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        proto_name = row["Protocol_name"]
        outcome_label = row.get("outcome_label", -1)
        ac50_log = row.get("ac50_log", np.nan)
        ac50_log = float(ac50_log) if pd.notna(ac50_log) else float("nan")
        cls_teacher = row["CLS"]
        item = {
            "smiles": row["SMILES"],
            "protocol_idx": self.protocol_to_idx[proto_name],
            "protocol_name": proto_name,
            "cls_teacher": torch.from_numpy(np.asarray(cls_teacher)).float(),
            "outcome_label": torch.tensor(outcome_label, dtype=torch.long),
            "ac50_log": torch.tensor(ac50_log, dtype=torch.float32),
        }
        if "dr_tokens" in row:
            item["dr_tokens"] = torch.from_numpy(np.asarray(row["dr_tokens"])).float()
        if "dr_valid_mask" in row:
            item["dr_valid_mask"] = torch.from_numpy(np.asarray(row["dr_valid_mask"])).bool()
        if self.metadata_vocabs is not None:
            idxs = []
            for col in ASSAY_METADATA_COLS:
                v = self.metadata_vocabs[col]
                raw = row[col] if col in row.index else None
                if raw is None or pd.isna(raw):
                    idxs.append(self._assay_model.to_idx(v, "Unknown"))
                else:
                    idxs.append(self._assay_model.to_idx(v, raw))
            item["assay_meta_idxs"] = torch.tensor(idxs, dtype=torch.long)
        return item
    

def collate_fn(batch):
    """Collate function for DataLoader."""
    out = {
        'smiles': [b['smiles'] for b in batch],
        'protocol_indices': torch.tensor([b['protocol_idx'] for b in batch], dtype=torch.long),
        'protocol_names': [b['protocol_name'] for b in batch],
        'cls_teacher': torch.stack([b['cls_teacher'] for b in batch]),
        'outcome_label': torch.stack([b['outcome_label'] for b in batch]),
        'ac50_log': torch.stack([b['ac50_log'] for b in batch]),
    }
    if 'dr_tokens' in batch[0]:
        out['dr_tokens'] = torch.stack([b['dr_tokens'] for b in batch])
    if 'dr_valid_mask' in batch[0]:
        out['dr_valid_mask'] = torch.stack([b['dr_valid_mask'] for b in batch])
    if "assay_meta_idxs" in batch[0]:
        out["assay_meta_idxs"] = torch.stack([b["assay_meta_idxs"] for b in batch])
    if "toxprint" in batch[0]:
        out["toxprint"] = torch.stack([b["toxprint"] for b in batch])
    if "input_ids" in batch[0] and "attention_mask" in batch[0]:
        out["input_ids"] = torch.stack([b["input_ids"] for b in batch])
        out["attention_mask"] = torch.stack([b["attention_mask"] for b in batch])
    if "protocol_indices" in out:
        out["protocol_id"] = out["protocol_indices"]
    return out


class BidirectionalCrossAttnTeacher(nn.Module):
    """
    Bi teacher: embedding = concat(mean(C'), mean(D')) projected to cls_dim.
    C' and D' come from bidirectional cross-attention:
      C' = CrossAttn(query=C_tokens, key=D_tokens, value=D_tokens)
      D' = CrossAttn(query=D_tokens, key=C_tokens, value=C_tokens)
    So mean(C') and mean(D') are context-aware summaries; then MLP(concat(mean(C'), mean(D'))).
    Optionally has outcome heads (activity, mechanism, AC50).

    ``c_padding_mask`` (True = padded chem token) and ``dr_valid_mask`` (True = valid DR position)
    follow the same convention as :class:`FusionTeacher`.
    """

    def __init__(self, chem_dim=768, dr_dim=None, dr_len=15, cls_dim=768, hidden_dim=512,
                 num_heads=8, dropout=0.1, with_outcome_heads=True):
        super().__init__()
        self.chem_dim = chem_dim
        self.dr_len = dr_len
        self._dr_dim = dr_dim
        self.with_outcome_heads = with_outcome_heads
        if dr_dim is not None and dr_dim != chem_dim:
            self.dr_proj = nn.Linear(dr_dim, chem_dim)
        else:
            self.dr_proj = None
        self.cross_attn_c_to_d = nn.MultiheadAttention(
            embed_dim=chem_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn_d_to_c = nn.MultiheadAttention(
            embed_dim=chem_dim, num_heads=num_heads, dropout=dropout, batch_first=True
        )
        self.mlp = nn.Sequential(
            nn.Linear(chem_dim * 2, chem_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(chem_dim * 2, cls_dim),
        )
        if with_outcome_heads:
            self.outcome_head = nn.Sequential(
                nn.Linear(cls_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 4),
            )
            self.head_ac50 = nn.Linear(cls_dim, 1)
        else:
            self.outcome_head = self.head_ac50 = None

    def forward(self, C_tokens, D_tokens, dr_valid_mask=None, c_padding_mask=None):
        d_dim = D_tokens.shape[-1]
        if self.dr_proj is not None:
            if d_dim != self.dr_proj.in_features:
                raise RuntimeError(
                    f"dr_tokens last dim {d_dim} != teacher dr_proj.in_features {self.dr_proj.in_features}. "
                    "Ensure teacher is built with dr_dim matching your assay backbone."
                )
            D_tokens = self.dr_proj(D_tokens)
        elif d_dim != self.chem_dim:
            raise RuntimeError(
                f"dr_tokens last dim {d_dim} != chem_dim {self.chem_dim} and dr_proj is None. "
                "Construct BidirectionalCrossAttnTeacher with dr_dim set."
            )
        key_padding_mask_d = None
        if dr_valid_mask is not None:
            key_padding_mask_d = ~dr_valid_mask.bool()  # True = ignore (masked DR positions as keys)
        C_prime, _ = self.cross_attn_c_to_d(
            query=C_tokens, key=D_tokens, value=D_tokens,
            key_padding_mask=key_padding_mask_d,
        )
        key_padding_mask_c = c_padding_mask.bool() if c_padding_mask is not None else None
        D_prime, _ = self.cross_attn_d_to_c(
            query=D_tokens, key=C_tokens, value=C_tokens,
            key_padding_mask=key_padding_mask_c,
        )
        if c_padding_mask is not None:
            m_c = (~c_padding_mask.bool()).unsqueeze(-1).float()
            C_summary = (C_prime * m_c).sum(dim=1) / m_c.sum(dim=1).clamp(min=1e-9)
        else:
            C_summary = C_prime.mean(dim=1)
        # Masked mean over D_prime so masked dose-response positions are not used in the summary
        if dr_valid_mask is not None:
            m = dr_valid_mask.bool().unsqueeze(-1).float()
            D_summary = (D_prime * m).sum(dim=1) / m.sum(dim=1).clamp(min=1e-9)
        else:
            D_summary = D_prime.mean(dim=1)
        teacher_embedding = self.mlp(torch.cat([C_summary, D_summary], dim=-1))
        if self.with_outcome_heads:
            outcome_logits = self.outcome_head(teacher_embedding)
            ac50_pred = self.head_ac50(teacher_embedding).squeeze(-1)
            return teacher_embedding, outcome_logits, ac50_pred
        return teacher_embedding


class FeatureFiLM(nn.Module):
    """Feature-wise Linear Modulation: ``(1+tanh(γ(cond))) ⊙ content + β(cond)``.

    Zero-init on the last layer so training starts near an identity transform.
    """

    def __init__(
        self,
        content_dim: int,
        cond_dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        c = int(content_dim)
        k = int(cond_dim)
        h = int(hidden_dim) if hidden_dim is not None else max(c, k)
        self.content_dim = c
        self.cond_dim = k
        self.net = nn.Sequential(
            nn.Linear(k, h),
            nn.ReLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(h, 2 * c),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, content: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        raw_g, beta = self.net(cond).chunk(2, dim=-1)
        gamma = 1.0 + torch.tanh(raw_g)
        return gamma * content + beta


class ClsConcatTeacher(nn.Module):
    """Co-adaptive Phase 1 teacher: ``z = proj(concat(h_chem_mean, assay_CLS))`` + branch heads on ``z``.

    Chemistry is mean-pooled ChemBERTa from ``h_chem_cache``; assay CLS is fixed per row from the backbone pkl.
    Freeze gate F1 uses this module's own ``mechanism_head`` (not the chem_text student heads on teacher ``z``).
    """

    def __init__(
        self,
        chem_dim: int,
        assay_cls_dim: int,
        cls_dim: int = 768,
        hidden_dim: int = 512,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.chem_dim = int(chem_dim)
        self.assay_cls_dim = int(assay_cls_dim)
        self.cls_dim = int(cls_dim)
        self.proj = nn.Linear(self.chem_dim + self.assay_cls_dim, self.cls_dim)
        self.mech_projector = nn.Sequential(
            nn.Linear(cls_dim, cls_dim),
            nn.LayerNorm(cls_dim),
            nn.ReLU(),
        )
        self.mechanism_head = nn.Sequential(
            nn.Linear(cls_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        self.nonmech_head = nn.Sequential(
            nn.Linear(cls_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def encode_z(self, h_chem: torch.Tensor, assay_cls: torch.Tensor) -> torch.Tensor:
        assay_cls = assay_cls.to(device=h_chem.device, dtype=h_chem.dtype)
        if assay_cls.dim() == 1:
            assay_cls = assay_cls.unsqueeze(0).expand(h_chem.size(0), -1)
        return self.proj(torch.cat([h_chem, assay_cls], dim=-1))

    def forward_branch(
        self, h_chem: torch.Tensor, assay_cls: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(mech_logits, nonmech_logits, z_teacher)``."""
        z = self.encode_z(h_chem, assay_cls)
        z_m = self.mech_projector(z)
        return self.mechanism_head(z_m), self.nonmech_head(z), z

    def forward(self, h_chem: torch.Tensor, assay_cls: torch.Tensor) -> torch.Tensor:
        return self.encode_z(h_chem, assay_cls)


class ClsFiLMTeacher(nn.Module):
    """Phase 1 teacher: ``z = proj(FiLM(h_chem; assay_CLS))`` — assay CLS modulates ChemBERTa.

    Same live + branch-CE training path as :class:`ClsScalarMixTeacher` / :class:`ClsConcatTeacher`.
    Used when ``PHASE1_CLS_FUSION=film`` (or ``auto`` and ``BRANCH_FEATURE_FUSION=film``) and ``TEACHER_TYPE=cls``.
    """

    def __init__(
        self,
        chem_dim: int,
        assay_cls_dim: int,
        cls_dim: int = 768,
        hidden_dim: int = 512,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.chem_dim = int(chem_dim)
        self.assay_cls_dim = int(assay_cls_dim)
        self.cls_dim = int(cls_dim)
        self.film = FeatureFiLM(
            content_dim=self.chem_dim,
            cond_dim=self.assay_cls_dim,
            hidden_dim=int(hidden_dim),
            dropout=float(dropout),
        )
        self.proj = nn.Linear(self.chem_dim, self.cls_dim)
        self.mech_projector = nn.Sequential(
            nn.Linear(cls_dim, cls_dim),
            nn.LayerNorm(cls_dim),
            nn.ReLU(),
        )
        self.mechanism_head = nn.Sequential(
            nn.Linear(cls_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        self.nonmech_head = nn.Sequential(
            nn.Linear(cls_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def encode_z(self, h_chem: torch.Tensor, assay_cls: torch.Tensor) -> torch.Tensor:
        assay_cls = assay_cls.to(device=h_chem.device, dtype=h_chem.dtype)
        if assay_cls.dim() == 1:
            assay_cls = assay_cls.unsqueeze(0).expand(h_chem.size(0), -1)
        return self.proj(self.film(h_chem, assay_cls))

    def forward_branch(
        self, h_chem: torch.Tensor, assay_cls: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(mech_logits, nonmech_logits, z_teacher)``."""
        z = self.encode_z(h_chem, assay_cls)
        z_m = self.mech_projector(z)
        return self.mechanism_head(z_m), self.nonmech_head(z), z

    def forward(self, h_chem: torch.Tensor, assay_cls: torch.Tensor) -> torch.Tensor:
        return self.encode_z(h_chem, assay_cls)


class ClsScalarMixTeacher(nn.Module):
    """Lite Phase 1 CLS teacher: ``z = w·h_chem + (1-w)·assay_CLS`` with learnable ``w=σ(α)``.

    ``α`` (and small branch heads) are trained with mech/non-mech CE so the mix weight is
    data-driven; student distills to ``z.detach()``. Not full concat→Linear co-adapt.
    """

    def __init__(
        self,
        cls_dim: int = 768,
        hidden_dim: int = 512,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.cls_dim = int(cls_dim)
        # σ(0)=0.5 → equal start; training may reweight chem vs assay.
        self.mix_logit = nn.Parameter(torch.zeros(()))
        self.mech_projector = nn.Sequential(
            nn.Linear(cls_dim, cls_dim),
            nn.LayerNorm(cls_dim),
            nn.ReLU(),
        )
        self.mechanism_head = nn.Sequential(
            nn.Linear(cls_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        self.nonmech_head = nn.Sequential(
            nn.Linear(cls_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 2),
        )

    def mix_weight(self) -> torch.Tensor:
        return torch.sigmoid(self.mix_logit)

    @staticmethod
    def _align_vec(x: torch.Tensor, dim: int) -> torch.Tensor:
        d = int(x.shape[-1])
        if d == dim:
            return x
        if d > dim:
            return x[..., :dim]
        return F.pad(x, (0, dim - d))

    def encode_z(self, h_chem: torch.Tensor, assay_cls: torch.Tensor) -> torch.Tensor:
        assay_cls = assay_cls.to(device=h_chem.device, dtype=h_chem.dtype)
        if assay_cls.dim() == 1:
            assay_cls = assay_cls.unsqueeze(0).expand(h_chem.size(0), -1)
        h_chem = self._align_vec(h_chem, self.cls_dim)
        assay_cls = self._align_vec(assay_cls, self.cls_dim)
        w = self.mix_weight()
        return w * h_chem + (1.0 - w) * assay_cls

    def forward_branch(
        self, h_chem: torch.Tensor, assay_cls: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z = self.encode_z(h_chem, assay_cls)
        z_m = self.mech_projector(z)
        return self.mechanism_head(z_m), self.nonmech_head(z), z

    def forward(self, h_chem: torch.Tensor, assay_cls: torch.Tensor) -> torch.Tensor:
        return self.encode_z(h_chem, assay_cls)


def _is_live_cls_teacher(module: Optional[nn.Module]) -> bool:
    return module is not None and isinstance(
        module, (ClsConcatTeacher, ClsScalarMixTeacher, ClsFiLMTeacher)
    )


def _branch_feature_fusion_is_film(cfg) -> bool:
    x = str(getattr(cfg, "BRANCH_FEATURE_FUSION", "concat") or "concat").strip().lower()
    x = x.replace("-", "_")
    return x in ("film", "fi_lm", "feature_wise_linear_modulation")


def normalize_phase1_cls_fusion(raw: object) -> str:
    """``scalar_mix`` | ``film`` | ``concat`` | ``auto``."""
    s = str(raw or "auto").strip().lower().replace("-", "_")
    if s in ("auto", "default", "inherit"):
        return "auto"
    if s in ("film", "fi_lm", "feature_wise_linear_modulation"):
        return "film"
    if s in ("scalar_mix", "scalar", "mix", "scalarmix"):
        return "scalar_mix"
    if s in ("concat", "co_adapt", "coadapt"):
        return "concat"
    raise ValueError(
        f"PHASE1_CLS_FUSION={raw!r}; expected 'auto', 'scalar_mix', 'film', or 'concat'."
    )


def phase1_cls_fusion_mode(cfg) -> str:
    """Resolved Phase 1 CLS fusion. ``--phase1-cls-fusion`` wins over the Phase 2 flag.

    ``auto`` keeps the previous link: ``BRANCH_FEATURE_FUSION=film`` selects the FiLM teacher;
    otherwise scalar mix or concat co-adapt.
    """
    if str(getattr(cfg, "TEACHER_TYPE", "bi")).strip().lower() != "cls":
        return "static"
    mode = normalize_phase1_cls_fusion(getattr(cfg, "PHASE1_CLS_FUSION", "auto"))
    if mode != "auto":
        return mode
    if _branch_feature_fusion_is_film(cfg):
        return "film"
    if bool(getattr(cfg, "PHASE1_CO_ADAPT_TEACHER", False)) or getattr(
        cfg, "PHASE1_TEACHER_MECH_AG_ANT_F1_MIN", None
    ) is not None:
        return "concat"
    if bool(getattr(cfg, "PHASE1_CLS_SCALAR_MIX", True)):
        return "scalar_mix"
    return "static"


def phase1_cls_film_enabled(cfg) -> bool:
    """FiLM Phase 1 teacher ``proj(FiLM(chem; assay_CLS))``."""
    return phase1_cls_fusion_mode(cfg) == "film"


def phase1_co_adapt_enabled(cfg) -> bool:
    """Full CLS-concat co-adaptation in Phase 1 (trainable Linear fuse; no static cache)."""
    return phase1_cls_fusion_mode(cfg) == "concat"


def phase1_cls_scalar_mix_enabled(cfg) -> bool:
    """Learnable scalar mix ``w·chem+(1-w)·assay`` for ``TEACHER_TYPE=cls``."""
    return phase1_cls_fusion_mode(cfg) == "scalar_mix"


def phase1_live_cls_teacher_enabled(cfg) -> bool:
    """Live CLS teacher (FiLM / co-adapt / scalar-mix) — all skip static cls cache."""
    return (
        phase1_cls_film_enabled(cfg)
        or phase1_co_adapt_enabled(cfg)
        or phase1_cls_scalar_mix_enabled(cfg)
    )

def _mean_pool_h_chem_from_cache(
    smiles_list: List[str],
    h_chem_cache: dict,
    device: torch.device,
) -> torch.Tensor:
    """(B, chem_dim) mean-pooled ChemBERTa vectors from the precomputed cache."""
    vecs = []
    for s in smiles_list:
        smi = str(s).strip()
        ent = h_chem_cache[smi]
        if "h_chem" in ent and "hidden" not in ent:
            vecs.append(ent["h_chem"].float())
            continue
        hidden, mask = ent["hidden"], ent["mask"]
        if mask.dtype != torch.bool:
            mask = mask.bool()
        if mask.dim() == 0:
            h = hidden.float().mean(dim=0)
        else:
            m = mask.unsqueeze(-1).float().to(hidden.device)
            h = (hidden.float() * m).sum(dim=0) / m.sum().clamp(min=1e-9)
        vecs.append(h)
    return torch.stack(vecs, dim=0).to(device, non_blocking=True)


def get_live_cls_concat_teacher_embedding(
    batch: dict,
    teacher_module: nn.Module,
    device: torch.device,
    h_chem_cache: Optional[dict],
) -> torch.Tensor:
    if h_chem_cache is None:
        raise RuntimeError("Co-adaptive CLS teacher requires h_chem_cache (mean or token ChemBERTa cache).")
    smiles = batch["smiles"]
    assay_cls = batch["cls_teacher"].to(device, non_blocking=True)
    h_chem = _mean_pool_h_chem_from_cache(smiles, h_chem_cache, device)
    return teacher_module(h_chem, assay_cls)


def _freeze_module_params(module: nn.Module) -> None:
    module.eval()
    for p in module.parameters():
        p.requires_grad = False


def _phase1_distill_trainable_params(
    model: nn.Module,
    teacher_module: Optional[nn.Module],
    *,
    teacher_frozen: bool,
) -> List[torch.nn.Parameter]:
    params = [p for p in model.parameters() if p.requires_grad]
    if teacher_module is not None and not teacher_frozen:
        params.extend([p for p in teacher_module.parameters() if p.requires_grad])
    return params


def _phase1_teacher_branch_ce_loss(
    teacher_module: nn.Module,
    batch: dict,
    h_chem_cache: dict,
    device: torch.device,
    mechanism_w: torch.Tensor,
    nonmech_w: torch.Tensor,
    *,
    loss_scope: str = "both",
) -> torch.Tensor:
    """Branch CE on teacher mech / non-mech heads (live CLS teacher Phase 1)."""
    branch_is_mech = batch["branch_is_mech"].to(device, non_blocking=True)
    mech3_label = batch["mech3_label"].to(device, non_blocking=True)
    nonmech2_label = batch["nonmech2_label"].to(device, non_blocking=True)
    h_chem = _mean_pool_h_chem_from_cache(batch["smiles"], h_chem_cache, device)
    assay_cls = batch["cls_teacher"].to(device, non_blocking=True)
    mech_logits, nonmech_logits, _ = teacher_module.forward_branch(h_chem, assay_cls)
    loss = torch.tensor(0.0, device=device)
    mask_mech = (branch_is_mech == 1) & (mech3_label >= 0)
    mask_non = (branch_is_mech == 0) & (nonmech2_label >= 0)
    scope = str(loss_scope or "both").strip().lower()
    if scope == "mech":
        mask_non = mask_non & False
    elif scope == "nonmech":
        mask_mech = mask_mech & False
    if mask_mech.any():
        loss = loss + F.cross_entropy(
            mech_logits[mask_mech], mech3_label[mask_mech], weight=mechanism_w, reduction="mean"
        )
    if mask_non.any():
        loss = loss + F.cross_entropy(
            nonmech_logits[mask_non], nonmech2_label[mask_non], weight=nonmech_w, reduction="mean"
        )
    return loss


@torch.no_grad()
def eval_co_adapt_teacher_mech_ag_ant_f1(
    teacher_module: nn.Module,
    val_loader: DataLoader,
    h_chem_cache: dict,
    device: torch.device,
) -> float:
    """Teacher mech ag+ant F1 from the teacher's own branch heads on ``z_teacher``."""
    teacher_module.eval()
    yt_list: List[np.ndarray] = []
    yp_list: List[np.ndarray] = []
    for batch in val_loader:
        if "branch_is_mech" not in batch:
            continue
        branch_is_mech = batch["branch_is_mech"].to(device, non_blocking=True)
        mech3_label = batch["mech3_label"].to(device, non_blocking=True)
        h_chem = _mean_pool_h_chem_from_cache(batch["smiles"], h_chem_cache, device)
        assay_cls = batch["cls_teacher"].to(device, non_blocking=True)
        mech_logits, _, _ = teacher_module.forward_branch(h_chem, assay_cls)
        mask_mech = (branch_is_mech == 1) & (mech3_label >= 0)
        if mask_mech.any():
            yt_list.append(mech3_label[mask_mech].detach().cpu().numpy())
            yp_list.append(mech_logits[mask_mech].argmax(dim=1).detach().cpu().numpy())
    if not yt_list:
        return float("nan")
    return mech_ag_ant_f1_from_label_arrays(np.concatenate(yt_list), np.concatenate(yp_list))


@torch.no_grad()
def eval_co_adapt_teacher_student_val_cos(
    model: nn.Module,
    teacher_module: nn.Module,
    val_loader: DataLoader,
    h_chem_cache: dict,
    device: torch.device,
    *,
    use_cache: bool,
) -> float:
    """Val mean cosine similarity between student ``z`` and co-adapt teacher ``z`` (alignment probe)."""
    model.eval()
    teacher_module.eval()
    cache_this = h_chem_cache if use_cache else None
    cos_vals: List[float] = []
    for batch in val_loader:
        smiles = batch["smiles"]
        protocol_idx = batch["protocol_indices"].to(device, non_blocking=True)
        fwd_kw = _phase1_student_forward_kwargs_for_model(model, batch, device)
        model_out = model(
            smiles,
            protocol_idx,
            h_chem_cache=cache_this,
            assay_meta_idxs=None,
            **fwd_kw,
        )
        if not isinstance(model_out, tuple):
            continue
        z_student = model_out[2]
        z_teacher = get_live_cls_concat_teacher_embedding(batch, teacher_module, device, h_chem_cache)
        zs = F.normalize(z_student.float(), dim=-1)
        zt = F.normalize(z_teacher.float(), dim=-1)
        cos_vals.append(F.cosine_similarity(zs, zt, dim=-1).mean().item())
    if not cos_vals:
        return float("nan")
    return float(np.mean(cos_vals))


def _phase1_distill_loss(
    z_student: torch.Tensor,
    z_teacher: torch.Tensor,
    *,
    phase1_loss_type: str,
    phase1_mse_alpha: float,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Cosine[+MSE] distillation; returns ``(loss, loss_cos, loss_mse)`` (cos/mse None if not cosine_plus_mse)."""
    if phase1_loss_type == "cosine_plus_mse":
        loss_cos = phase1_cosine_loss(z_student, z_teacher)
        loss_mse = phase1_mse_loss(z_student, z_teacher)
        return loss_cos + phase1_mse_alpha * loss_mse, loss_cos, loss_mse
    loss_mse = phase1_mse_loss(z_student, z_teacher)
    return loss_mse, None, None


_BI_CROSSATTN_SINGLETON: Dict[Tuple[int, int, int, str], nn.Module] = {}


def _shared_bidirectional_crossattn_teacher(chem_dim: int, dr_dim: int, cls_dim: int, device) -> nn.Module:
    """Deterministic :class:`BidirectionalCrossAttnTeacher` per (chem_dim, dr_dim, cls_dim, device) for cache + live fallback."""
    dev_s = str(device)
    key = (int(chem_dim), int(dr_dim), int(cls_dim), dev_s)
    m = _BI_CROSSATTN_SINGLETON.get(key)
    if m is not None:
        return m
    seed = int(hashlib.sha256(repr(key).encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
    torch.manual_seed(seed)
    mod = BidirectionalCrossAttnTeacher(
        chem_dim=chem_dim,
        dr_dim=dr_dim,
        dr_len=15,
        cls_dim=cls_dim,
        hidden_dim=int(getattr(ProtocolConfig, "HIDDEN_DIM", 1024)),
        num_heads=8,
        dropout=float(getattr(ProtocolConfig, "DROPOUT", 0.15)),
        with_outcome_heads=False,
    ).to(device)
    mod.eval()
    _BI_CROSSATTN_SINGLETON[key] = mod
    return mod


# Text-side fusion teacher: same class as the DR teacher, but the D-side dimension is the text
# encoder's hidden size and the random init draws from a *separate* seed namespace so the two
# teachers have independent weights even when (chem_dim, dr_dim, cls_dim, device) happen to match.
_BI_CROSSATTN_TEXT_SINGLETON: Dict[Tuple[int, int, int, str], nn.Module] = {}


def _shared_bidirectional_crossattn_text_teacher(
    chem_dim: int, text_dim: int, cls_dim: int, device
) -> nn.Module:
    """Deterministic :class:`BidirectionalCrossAttnTeacher` for the text-side fusion teacher.

    Per ``(chem_dim, text_dim, cls_dim, device)`` we instantiate a separate singleton with an
    independent seed (namespace tag ``"text_teacher_v1"``) so the random-init weights are
    *not* shared with the DR-side teacher. Module is in ``eval`` mode and never trained — its
    role is to deterministically mix ChemBERTa token grids with BioLinkBERT / PubMedBERT
    protocol-text tokens for the cached distillation target.
    """
    dev_s = str(device)
    key = (int(chem_dim), int(text_dim), int(cls_dim), dev_s)
    m = _BI_CROSSATTN_TEXT_SINGLETON.get(key)
    if m is not None:
        return m
    seed_input = ("text_teacher_v1",) + key
    seed = int(hashlib.sha256(repr(seed_input).encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)
    torch.manual_seed(seed)
    mod = BidirectionalCrossAttnTeacher(
        chem_dim=chem_dim,
        dr_dim=text_dim,
        dr_len=int(getattr(ProtocolConfig, "BRANCH_TEXT_TEACHER_MAX_LEN", 256)),
        cls_dim=cls_dim,
        hidden_dim=int(getattr(ProtocolConfig, "HIDDEN_DIM", 1024)),
        num_heads=8,
        dropout=float(getattr(ProtocolConfig, "DROPOUT", 0.15)),
        with_outcome_heads=False,
    ).to(device)
    mod.eval()
    _BI_CROSSATTN_TEXT_SINGLETON[key] = mod
    return mod


def load_protocol_text_tokens(path) -> Optional[Dict[str, Dict[str, torch.Tensor]]]:
    """Load offline ``.pt`` cache of per-protocol text-encoder token grids.

    The file is produced by ``text_teacher_protocol_cache.py`` and contains
    ``{"protocol_names": list[str], "text_tokens": Tensor(N, L, H),
       "text_valid_mask": Tensor(N, L) bool, "model_name": str, "max_len": int}``.

    Returns ``{protocol_name: {"tokens": Tensor(L_p, H), "mask": Tensor(L_p) bool}}`` with
    each protocol's padded positions stripped (so downstream cache building does not have to
    re-pad twice). ``None`` if ``path`` is missing or the file does not exist.
    """
    if path is None:
        return None
    p = Path(path)
    if not p.exists():
        logging.warning(
            "Text-teacher token cache not found: %s — text-side teacher will be disabled.", p
        )
        return None
    payload = torch.load(p, map_location="cpu", weights_only=False)
    names = payload["protocol_names"]
    text_tokens = payload["text_tokens"]
    text_valid_mask = payload["text_valid_mask"]
    if (
        len(names) != int(text_tokens.size(0))
        or len(names) != int(text_valid_mask.size(0))
        or text_tokens.size(1) != text_valid_mask.size(1)
    ):
        raise ValueError(
            "Inconsistent text-teacher cache shapes: "
            f"names={len(names)} tokens={tuple(text_tokens.shape)} mask={tuple(text_valid_mask.shape)}."
        )
    lookup: Dict[str, Dict[str, torch.Tensor]] = {}
    for i, name in enumerate(names):
        m = text_valid_mask[i].bool()
        L = int(m.sum().item())
        if L <= 0:
            raise ValueError(f"Empty text-teacher tokens for protocol {name!r} in {p}.")
        lookup[str(name)] = {
            "tokens": text_tokens[i, :L].contiguous().float(),
            "mask": m[:L].contiguous(),
        }
    logging.info(
        "Loaded text-teacher tokens: %d protocols, hidden_size=%d, model=%r (from %s).",
        len(lookup),
        int(text_tokens.size(-1)),
        payload.get("model_name"),
        p,
    )
    return lookup


def _build_bi_crossattn_text_teacher_cache(
    full_df_curve,
    h_chem_cache,
    protocol_text_lookup: Dict[str, Dict[str, torch.Tensor]],
    cls_dim: int,
    device,
    chem_dim: int,
    text_dim: int,
    batch_size: int = 128,
    *,
    text_teacher: Optional[nn.Module] = None,
) -> Dict[Tuple[str, str], torch.Tensor]:
    """Bidirectional cross-attention **text** teacher cache: ``cls_dim`` embedding per (smiles, protocol).

    Mirrors :func:`_build_bi_crossattn_teacher_cache` but the D-side comes from a per-protocol
    text-token lookup (only 102 unique protocols, so the same text grid is reused across all
    SMILES paired with that protocol). The teacher itself is a *separate* random-init singleton
    (see :func:`_shared_bidirectional_crossattn_text_teacher`) so its weights are independent
    of the DR-side teacher.
    """
    if (
        h_chem_cache is None
        or not protocol_text_lookup
        or full_df_curve is None
        or len(full_df_curve) == 0
    ):
        return {}
    if "SMILES" not in full_df_curve.columns or "Protocol_name" not in full_df_curve.columns:
        return {}
    teacher = (
        text_teacher
        if text_teacher is not None
        else _shared_bidirectional_crossattn_text_teacher(chem_dim, text_dim, cls_dim, device)
    )
    pairs = (
        full_df_curve[["SMILES", "Protocol_name"]]
        .astype({"SMILES": str, "Protocol_name": str})
        .drop_duplicates()
        .reset_index(drop=True)
    )
    cache: Dict[Tuple[str, str], torch.Tensor] = {}
    skipped_chem = 0
    skipped_text = 0
    for start in range(0, len(pairs), batch_size):
        end = min(start + batch_size, len(pairs))
        batch_df = pairs.iloc[start:end]
        smiles_list = [str(s).strip() for s in batch_df["SMILES"].tolist()]
        proto_list = [str(p) for p in batch_df["Protocol_name"].tolist()]
        if any(s not in h_chem_cache for s in smiles_list):
            skipped_chem += sum(1 for s in smiles_list if s not in h_chem_cache)
            continue
        if any(p not in protocol_text_lookup for p in proto_list):
            skipped_text += sum(1 for p in proto_list if p not in protocol_text_lookup)
            continue
        C_tokens, c_padding_mask, _ = get_batch_embeddings_from_cache(
            h_chem_cache, smiles_list, device
        )
        t_list = [protocol_text_lookup[p]["tokens"] for p in proto_list]
        m_list = [protocol_text_lookup[p]["mask"] for p in proto_list]
        max_T = max(int(t.size(0)) for t in t_list)
        T_tokens = torch.zeros(len(t_list), max_T, text_dim, device=device, dtype=torch.float32)
        text_valid_mask = torch.zeros(len(t_list), max_T, dtype=torch.bool, device=device)
        for i, (t, m) in enumerate(zip(t_list, m_list)):
            L_p = int(t.size(0))
            T_tokens[i, :L_p] = t.to(device)
            text_valid_mask[i, :L_p] = m.to(device)
        with torch.no_grad():
            out = teacher(
                C_tokens, T_tokens, dr_valid_mask=text_valid_mask, c_padding_mask=c_padding_mask
            )
        emb = out[0] if isinstance(out, tuple) else out
        for i, (_, row) in enumerate(batch_df.iterrows()):
            cache[(str(row["SMILES"]).strip(), str(row["Protocol_name"]))] = emb[i].cpu().clone()
    if skipped_chem or skipped_text:
        logging.info(
            "  Text-teacher cache build: skipped %d pair(s) missing ChemBERTa cache, "
            "%d pair(s) missing protocol text. Built %d/%d (smiles, protocol) entries.",
            skipped_chem,
            skipped_text,
            len(cache),
            len(pairs),
        )
    return cache


def build_text_teacher_embedding_cache(
    full_df_curve,
    h_chem_cache,
    protocol_text_lookup: Optional[Dict[str, Dict[str, torch.Tensor]]],
    cls_dim: int,
    device,
    chem_dim: Optional[int],
    text_dim: Optional[int],
    *,
    text_teacher_state_path: Optional[Union[str, Path]] = None,
) -> Dict[Tuple[str, str], torch.Tensor]:
    """Top-level builder for the text-side teacher embedding cache (parallels :func:`build_teacher_embedding_cache`).

    Returns ``{(smiles, protocol_name): Tensor(cls_dim,)}`` — same shape/keying as the DR
    teacher cache, so the two caches are interchangeable as Phase-1 distillation targets.

    When ``text_teacher_state_path`` is set (e.g. ``text_teacher_trained.pt`` from ``distill_stadalone.py``),
    weights are loaded instead of using the random-init text fusion singleton.
    """
    if h_chem_cache is None or protocol_text_lookup is None or chem_dim is None or text_dim is None:
        return {}
    text_teacher = None
    if text_teacher_state_path is not None:
        text_teacher = load_trained_text_crossattn_teacher(
            text_teacher_state_path, int(chem_dim), int(text_dim), int(cls_dim), device
        )
    return _build_bi_crossattn_text_teacher_cache(
        full_df_curve,
        h_chem_cache,
        protocol_text_lookup,
        cls_dim,
        device,
        chem_dim,
        text_dim,
        text_teacher=text_teacher,
    )


def get_text_teacher_embedding(
    batch,
    device,
    text_teacher_embedding_cache: Optional[Dict[Tuple[str, str], torch.Tensor]],
) -> Optional[torch.Tensor]:
    """Return ``Tensor(B, cls_dim)`` of text-teacher embeddings for a batch, or ``None`` on full miss.

    Looks up each ``(smiles, protocol_name)`` in the cache. If *any* pair is missing the term
    is treated as unavailable for the whole batch (mirrors :func:`get_teacher_embedding`'s
    fallback). The Phase 1 loss code skips the text term when this returns ``None``.
    """
    if text_teacher_embedding_cache is None or len(text_teacher_embedding_cache) == 0:
        return None
    smiles = batch.get("smiles")
    protocol_names = batch.get("protocol_names")
    if smiles is None or protocol_names is None:
        return None
    embs = []
    for s, p in zip(smiles, protocol_names):
        key = (str(s).strip(), str(p))
        e = text_teacher_embedding_cache.get(key)
        if e is None:
            return None
        embs.append(e.to(device, non_blocking=True))
    return torch.stack(embs, dim=0)


class FusionTeacher(nn.Module):
    """
    Fusion teacher: embedding = concat(mean(C'), mean(D')) projected to cls_dim.
    C' and D' come from self-attention over the fused sequence:
      fused = [C_tokens; D_tokens], out = TransformerEncoder(fused)
      C' = out[:, :L_chem], D' = out[:, L_chem:]  (split back by position)
    So mean(C') and mean(D') are the Chem and DR parts of the fused representation; then MLP(concat(mean(C'), mean(D'))).
    Optionally has outcome heads. Requires dr_dim in __init__ when dr_dim != chem_dim.
    """

    def __init__(self, chem_dim=768, dr_dim=None, dr_len=15, cls_dim=768, hidden_dim=512,
                 num_heads=8, dropout=0.1, num_layers=2, with_outcome_heads=True):
        super().__init__()
        self.chem_dim = chem_dim
        self.dr_len = dr_len
        self.with_outcome_heads = with_outcome_heads
        if dr_dim is not None and dr_dim != chem_dim:
            self.dr_proj = nn.Linear(dr_dim, chem_dim)
        else:
            self.dr_proj = None
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=chem_dim, nhead=num_heads, dim_feedforward=chem_dim * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.mlp = nn.Sequential(
            nn.Linear(chem_dim * 2, chem_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(chem_dim, cls_dim),
        )
        if with_outcome_heads:
            self.outcome_head = nn.Sequential(
                nn.Linear(cls_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 4)
            )
            self.head_ac50 = nn.Linear(cls_dim, 1)
        else:
            self.outcome_head = self.head_ac50 = None

    def forward(self, C_tokens, D_tokens, dr_valid_mask=None, c_padding_mask=None):
        d_dim = D_tokens.shape[-1]
        if self.dr_proj is not None:
            if d_dim != self.dr_proj.in_features:
                raise RuntimeError(f"dr_tokens last dim {d_dim} != FusionTeacher dr_proj.in_features {self.dr_proj.in_features}. Construct with dr_dim set.")
            D_tokens = self.dr_proj(D_tokens)
        elif d_dim != self.chem_dim:
            raise RuntimeError(f"dr_tokens last dim {d_dim} != chem_dim {self.chem_dim} and dr_proj is None. Construct FusionTeacher with dr_dim set.")
        fused = torch.cat([C_tokens, D_tokens], dim=1)
        L_chem = C_tokens.size(1)
        L_dr = D_tokens.size(1)
        key_padding_mask = None
        if c_padding_mask is not None or dr_valid_mask is not None:
            c_part = c_padding_mask.bool() if c_padding_mask is not None else torch.zeros(fused.size(0), L_chem, dtype=torch.bool, device=fused.device)
            pad_D = (~dr_valid_mask.bool()) if dr_valid_mask is not None else torch.zeros(fused.size(0), L_dr, dtype=torch.bool, device=fused.device)
            key_padding_mask = torch.cat([c_part, pad_D], dim=1)
        out = self.transformer(fused, src_key_padding_mask=key_padding_mask)
        # Split back: C' = out[:, :L_chem], D' = out[:, L_chem:]; then concat(mean(C'), mean(D')).
        out_c = out[:, :L_chem]
        out_d = out[:, L_chem:]
        if key_padding_mask is not None:
            kpm = key_padding_mask.bool()
            mask_c = (~kpm[:, :L_chem]).unsqueeze(-1).float()
            mask_d = (~kpm[:, L_chem:]).unsqueeze(-1).float()
            n_c = mask_c.sum(dim=1).clamp(min=1e-9)
            n_d = mask_d.sum(dim=1).clamp(min=1e-9)
            mean_c = (out_c * mask_c).sum(dim=1) / n_c
            mean_d = (out_d * mask_d).sum(dim=1) / n_d
        else:
            mean_c = out_c.mean(dim=1)
            mean_d = out_d.mean(dim=1)
        teacher_embedding = self.mlp(torch.cat([mean_c, mean_d], dim=-1))
        if self.with_outcome_heads:
            outcome_logits = self.outcome_head(teacher_embedding)
            ac50_pred = self.head_ac50(teacher_embedding).squeeze(-1)
            return teacher_embedding, outcome_logits, ac50_pred
        return teacher_embedding


# Single source of truth: ``model.ALLOWED_CURVE_CLASS2_FOR_AGG`` — set via ``ProtocolConfig.USE_CC2`` in config.py.
ALLOWED_CURVE_CLASS2_FOR_AGG = _assay_model.ALLOWED_CURVE_CLASS2_FOR_AGG

# Assay Mode → branch (branch student / CC2 inference). Disjoint sets; any other Mode → branch unknown (-1).
# Dual Mode ``agonist and antagonist`` is excluded (those Tox21 protocols are dropped; see
# ``DUAL_MODE_MECH_PROTOCOLS``). Mechanism supervision is Mode-conditional binary:
# agonist Mode → agonist/inactive only; antagonist Mode → antagonist/inactive only.
MECH_ASSAY_MODES = frozenset({"agonist", "antagonist"})
NONMECH_ASSAY_MODES = frozenset({"activation", "inhibition", "cytotoxicity"})
# Only Tox21 protocols with Mode ``agonist and antagonist``; dropped from branch MC pools.
DUAL_MODE_MECH_PROTOCOLS = frozenset(
    {
        "tox21-chrm1-p1",
        "tox21-trhr-hek293-p1",
        "tox21-htr2a-p1",
    }
)
# When Assay_outcome / flat outcome is unknown (-1), do **not** invent mechanism labels from CC2.
# Mechanism supervision requires author Assay_outcome (collapsed) × Mode-masked allowed CC2.
# Non-mechanism modes still use CC2 alone (see compute_branch_label_arrays).
CC2_MAGNITUDE_5_VALUES = frozenset({5.0, -5.0})
CC2_NONMECH_ACTIVE = frozenset(x for x in ALLOWED_CURVE_CLASS2_FOR_AGG if abs(x) < 4)
CC2_NONMECH_INACTIVE = frozenset(x for x in ALLOWED_CURVE_CLASS2_FOR_AGG if abs(x) == 4)
CC2_MECH_ACTIVE = CC2_NONMECH_ACTIVE
CC2_MECH_INACTIVE = CC2_NONMECH_INACTIVE
# Former unknown-Assay_outcome mech protocols (Tox21 authors now publish outcomes in combined.txt).
# Kept for startup logging only — labeling always prefers Assay_outcome; no CC2 imputation.
FORMER_UNKNOWN_OUTCOME_MECH_PROTOCOLS = frozenset(
    {
        "tox21-adrb2-agonist-p1",
        "tox21-adrb2-antagonist-p1",
        "tox21-cre-agonist-p1",
        "tox21-cre-antagonist-p1",
        "tox21-drd2-agonist-p1",
        "tox21-drd2-antagonist-p1",
        "tox21-gnrhr-hek293-p2",
        "tox21-kiss1r-hek293-p2",
        "tox21-kiss1r-wt-p2",
        "tox21-ks-are-p1",
        "tox21-ms-p53-p1",
        "tox21-ms-p53-p2",
        "tox21-p53-bla-p7",
        "tox21-pr-bla-agonist-p1",
        "tox21-pr-bla-antagonist-p1",
        "tox21-pxr-p1",
        "tox21-sbe-bla-agonist-p1",
        "tox21-sbe-bla-antagonist-p1",
    }
)


def _branch_cc2_5_in_mech_enabled() -> bool:
    """True when CC2 magnitude 5 may enter branch aggregation/labels (mech and non-mech).

    Config knob name is historical (``ALLOW_CC2_MAGNITUDE_5_IN_MECH_AGG``); when on, non-mech
    also treats magnitude 5 as an allowed active CC2.
    """
    if getattr(ProtocolConfig, "ALLOW_CC2_MAGNITUDE_5_IN_MECH_AGG", None) is not None:
        return bool(getattr(ProtocolConfig, "ALLOW_CC2_MAGNITUDE_5_IN_MECH_AGG"))
    return bool(getattr(_assay_model.Config, "ALLOW_CC2_MAGNITUDE_5", False))


def is_mech_assay_mode(mode: object) -> bool:
    m = str(mode or "").strip().lower()
    return m in MECH_ASSAY_MODES


def is_nonmech_assay_mode(mode: object) -> bool:
    m = str(mode or "").strip().lower()
    return m in NONMECH_ASSAY_MODES


def mech_allowed_cc2_for_agg(base: frozenset | set | None = None) -> frozenset:
    """Allowed CC2 magnitudes for mechanism-branch replicate aggregation (before Mode×sign)."""
    allowed = frozenset(base if base is not None else ALLOWED_CURVE_CLASS2_FOR_AGG)
    if _branch_cc2_5_in_mech_enabled():
        return frozenset(set(allowed) | CC2_MAGNITUDE_5_VALUES)
    return allowed


def nonmech_allowed_cc2_for_agg(base: frozenset | set | None = None) -> frozenset:
    """Allowed CC2 values for non-mechanism-branch replicate aggregation.

    When magnitude-5 is enabled, ``±5`` are included and count as active (same flag as mech).
    Non-mech has no Mode×sign filter — only the magnitude whitelist.
    """
    allowed = frozenset(base if base is not None else ALLOWED_CURVE_CLASS2_FOR_AGG)
    if _branch_cc2_5_in_mech_enabled():
        return frozenset(set(allowed) | CC2_MAGNITUDE_5_VALUES)
    return frozenset(x for x in allowed if abs(float(x)) != 5.0)


def _mech_cc2_for_mode_sign(mode: object, allowed: frozenset | set) -> frozenset:
    """Intersect mech-allowed CC2 with assay Mode intention (sign filter).

    - ``agonist``: keep ``CC2 >= 0`` (agonist-direction actives + inactive ``4``; drop ``CC2 < 0``).
    - ``antagonist``: keep ``CC2 < 0`` or inactive ``abs(CC2)==4`` (drop positive actives).
    - Any other Mode (incl. legacy dual Mode): no sign filter (dual-mode protocols are dropped separately).
    """
    m = str(mode or "").strip().lower()
    if m == "agonist":
        return frozenset(x for x in allowed if float(x) >= 0.0)
    if m == "antagonist":
        return frozenset(
            x for x in allowed if float(x) < 0.0 or abs(float(x)) == 4.0
        )
    return frozenset(allowed)


def drop_dual_mode_mech_protocols(df: pd.DataFrame) -> pd.DataFrame:
    """Remove the three Tox21 dual-Mode (``agonist and antagonist``) protocols from a dataframe."""
    if df is None or len(df) == 0 or "Protocol_name" not in df.columns:
        return df
    proto = df["Protocol_name"].astype(str).str.strip()
    mask = proto.isin(DUAL_MODE_MECH_PROTOCOLS)
    n_drop = int(mask.sum())
    if n_drop <= 0:
        return df
    logging.info(
        "Dropped %s rows from dual-Mode mech protocols %s.",
        f"{n_drop:,}",
        sorted(DUAL_MODE_MECH_PROTOCOLS),
    )
    return df.loc[~mask].copy()


def allowed_cc2_for_mode(mode: object, base: frozenset | set | None = None) -> frozenset:
    """Per-row allowed Curve_class2 for branch-aware filtering / aggregation.

    Mechanism assays apply Mode×sign (agonist vs antagonist intention). Non-mechanism assays
    use the magnitude whitelist only (optional ``±5`` as active). Unknown / missing Mode falls
    back to the base whitelist with no sign filter.
    """
    if is_mech_assay_mode(mode):
        return _mech_cc2_for_mode_sign(mode, mech_allowed_cc2_for_agg(base))
    if is_nonmech_assay_mode(mode):
        return nonmech_allowed_cc2_for_agg(base)
    return frozenset(base if base is not None else ALLOWED_CURVE_CLASS2_FOR_AGG)


def sync_branch_cc2_label_constants(base: frozenset | set | None = None) -> None:
    """Refresh mech/non-mech CC2 active/inactive sets after whitelist / CC2=5 toggle.

    Global active sets are magnitude-based (both signs). Mode×sign is applied only in
    :func:`allowed_cc2_for_mode` at filter/aggregate time, not here — labeling on already
    filtered curves still uses these magnitude sets with ``outcome_collapsed``.
    """
    global CC2_NONMECH_ACTIVE, CC2_NONMECH_INACTIVE, CC2_MECH_ACTIVE, CC2_MECH_INACTIVE
    nonmech_allowed = nonmech_allowed_cc2_for_agg(base)
    mech_allowed = mech_allowed_cc2_for_agg(base)
    CC2_NONMECH_ACTIVE = frozenset(
        x for x in nonmech_allowed if abs(float(x)) < 4 or abs(float(x)) == 5.0
    )
    CC2_NONMECH_INACTIVE = frozenset(x for x in nonmech_allowed if abs(float(x)) == 4)
    CC2_MECH_ACTIVE = frozenset(
        x for x in mech_allowed if abs(float(x)) < 4 or abs(float(x)) == 5.0
    )
    CC2_MECH_INACTIVE = frozenset(x for x in mech_allowed if abs(float(x)) == 4)


sync_branch_cc2_label_constants()


def _cc2_in_allowed(value: object, allowed: frozenset | set) -> bool:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return False
    try:
        v = round(float(value), 1)
    except (TypeError, ValueError):
        return False
    return any(np.isclose(v, float(a), rtol=0, atol=1e-5) for a in allowed)


def filter_branch_allowed_curve_class2(
    df: pd.DataFrame,
    *,
    base_allowed: frozenset | set | None = None,
) -> pd.DataFrame:
    """Keep replicate rows whose CC2 is allowed for the assay Mode (incl. mech Mode×sign)."""
    if "Curve_class2" not in df.columns:
        return df.copy()
    if "Mode" not in df.columns:
        return filter_allowed_curve_class2(df, allowed=base_allowed)
    out = df.copy()
    out["Curve_class2"] = pd.to_numeric(out["Curve_class2"], errors="coerce")
    keep = []
    for _, row in out.iterrows():
        keep.append(_cc2_in_allowed(row["Curve_class2"], allowed_cc2_for_mode(row.get("Mode"), base_allowed)))
    mask = np.asarray(keep, dtype=bool)
    n_before = len(out)
    out = out.loc[mask].reset_index(drop=True)
    if n_before - len(out) > 0:
        logging.info(
            "Branch-aware CC2 filter: kept %s rows, dropped %s.",
            f"{len(out):,}",
            f"{n_before - len(out):,}",
        )
    return out


def split_by_branch_allowed_curve_class2(
    df: pd.DataFrame,
    *,
    base_allowed: frozenset | set | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split replicates into branch-aware allowed vs disallowed CC2 (mech Mode×sign)."""
    if "Curve_class2" not in df.columns:
        return df.copy().reset_index(drop=True), pd.DataFrame()
    if "Mode" not in df.columns:
        return split_by_allowed_curve_class2(df, allowed=base_allowed)
    df = df.copy()
    df["Curve_class2"] = pd.to_numeric(df["Curve_class2"], errors="coerce")
    keep = []
    for _, row in df.iterrows():
        keep.append(_cc2_in_allowed(row["Curve_class2"], allowed_cc2_for_mode(row.get("Mode"), base_allowed)))
    mask = np.asarray(keep, dtype=bool)
    return df.loc[mask].reset_index(drop=True), df.loc[~mask].reset_index(drop=True)


# Non-mechanism 2-class head indices (same as branch student NONMECH_CLASS_*).
_BR_NONMECH_ACTIVE = 0
_BR_NONMECH_INACTIVE = 1


def compute_branch_label_arrays(
    df: pd.DataFrame,
    *,
    emit_mode_warnings: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``branch_is_mech``, mechanism label array (``mech3``; store as column ``mech3_label``), ``nonmech2_label`` (int64; -1 = ignore / unknown).

    Same routing and CC2 rules as ``add_branch_labels`` in the branch MC runner (Mode → mechanism vs non-mechanism;
    ``mech3`` from ``outcome_collapsed`` + CC2 on mech rows; ``nonmech2`` from CC2 on non-mech rows only).

    Mechanism ``mech3`` is 3-class Mode-masked: agonist Mode → {0, 2}; antagonist Mode → {1, 2};
    Mode-mismatched actives stay -1. Dual-Mode protocols are not in ``MECH_ASSAY_MODES`` (dropped upstream).
    Mechanism labels require ``outcome_collapsed`` from author Assay_outcome (plus allowed CC2); unknown /
    missing Assay_outcome stays ``mech3_label`` = -1 (no CC2 imputation).

    Requires ``outcome_collapsed`` and ``Curve_class2`` when present; ``Mode`` optional (else all branch -1).
    """
    n = len(df)
    mech3 = np.full(n, -1, dtype=np.int64)
    nonmech2 = np.full(n, -1, dtype=np.int64)
    branch_is_mech = np.full(n, -1, dtype=np.int64)
    if "Mode" not in df.columns:
        return branch_is_mech, mech3, nonmech2
    mode_s = df["Mode"].fillna("").astype(str).str.strip().str.lower()
    mode_s = mode_s.replace({"nan": "", "none": "", "unknown": "", "na": "", "n/a": "", "null": ""})
    mode_vals = mode_s.values
    is_mech_mode = np.isin(mode_vals, list(MECH_ASSAY_MODES))
    is_non_mech_mode = np.isin(mode_vals, list(NONMECH_ASSAY_MODES))
    has_mode = mode_vals != ""
    n_missing_mode = int((~has_mode).sum())
    n_other_mode = int((has_mode & ~is_mech_mode & ~is_non_mech_mode).sum())
    if emit_mode_warnings:
        if n_missing_mode > 0:
            logging.warning(
                "Mode missing/unknown after normalization for %s/%s rows (%.2f%%); branch_is_mech remains -1 for these rows.",
                f"{n_missing_mode:,}",
                f"{len(df):,}",
                100.0 * float(n_missing_mode) / max(1, len(df)),
            )
        if n_other_mode > 0:
            logging.warning(
                "Mode not in MECH_ASSAY_MODES or NONMECH_ASSAY_MODES for %s rows (%.2f%%); branch_is_mech=-1.",
                f"{n_other_mode:,}",
                100.0 * float(n_other_mode) / max(1, len(df)),
            )
    branch_is_mech[has_mode & is_mech_mode] = 1
    branch_is_mech[has_mode & is_non_mech_mode] = 0

    if "outcome_collapsed" not in df.columns or "Curve_class2" not in df.columns:
        return branch_is_mech, mech3, nonmech2

    oc = df["outcome_collapsed"].fillna("unknown").astype(str).str.strip().str.lower()
    cc = pd.to_numeric(df["Curve_class2"], errors="coerce").values
    finite = np.isfinite(cc)
    in_mech_a = curve_class2_in_set(cc, CC2_MECH_ACTIVE)
    in_mech_i = curve_class2_in_set(cc, CC2_MECH_INACTIVE)
    in_nm_a = curve_class2_in_set(cc, CC2_NONMECH_ACTIVE)
    in_nm_i = curve_class2_in_set(cc, CC2_NONMECH_INACTIVE)

    bm = branch_is_mech == 1
    # Mechanism head is 3-class (0=agonist, 1=antagonist, 2=inactive), Mode-masked:
    # agonist Mode → {agonist, inactive}; antagonist Mode → {antagonist, inactive};
    # Mode-mismatched actives / cytotoxic / unknown Assay_outcome → -1 (no CC2 imputation).
    mode_ag = mode_vals == "agonist"
    mode_ant = mode_vals == "antagonist"
    mech3[bm & mode_ag & oc.eq("agonist") & finite & in_mech_a] = 0
    mech3[bm & mode_ant & oc.eq("antagonist") & finite & in_mech_a] = 1
    mech3[bm & oc.eq("inactive") & finite & in_mech_i] = 2

    bn = branch_is_mech == 0
    nonmech2[bn & finite & in_nm_a] = _BR_NONMECH_ACTIVE
    nonmech2[bn & finite & in_nm_i] = _BR_NONMECH_INACTIVE

    return branch_is_mech, mech3, nonmech2


_MECH_AUTHOR_OUTCOME_LOGGED = False


def log_mech_unknown_outcome_cc2_recovery(df: pd.DataFrame) -> None:
    """Log the 18 former unknown-outcome mech protocols: author Assay_outcome labels (no CC2 imputation).

    Emits once per process. Warns if any of those protocols are still fully unknown.
    """
    global _MECH_AUTHOR_OUTCOME_LOGGED
    if _MECH_AUTHOR_OUTCOME_LOGGED:
        return
    need = {"Protocol_name", "Mode", "outcome_collapsed", "mech3_label", "branch_is_mech"}
    if df is None or len(df) == 0 or not need.issubset(df.columns):
        return
    oc = df["outcome_collapsed"].fillna("unknown").astype(str).str.strip().str.lower()
    oc_unk = oc.isin(["unknown", "", "nan", "none", "na", "n/a", "null"])
    bm = pd.to_numeric(df["branch_is_mech"], errors="coerce").fillna(-1).astype(int).eq(1)
    target = FORMER_UNKNOWN_OUTCOME_MECH_PROTOCOLS
    present = sorted(set(df.loc[bm, "Protocol_name"].astype(str)) & target)
    if not present:
        return
    _MECH_AUTHOR_OUTCOME_LOGGED = True
    logging.info(
        "Former unknown-Assay_outcome mech protocols (%s of %s in pool): using author Assay_outcome "
        "× Mode-masked CC2 only (no CC2 imputation when outcome is unknown).",
        f"{len(present):,}",
        f"{len(target):,}",
    )
    still_full_unk = []
    for proto in present:
        g = df.loc[bm & df["Protocol_name"].astype(str).eq(proto)]
        m3 = pd.to_numeric(g["mech3_label"], errors="coerce").fillna(-1).astype(int)
        mode = (
            g["Mode"].fillna("").astype(str).str.strip().str.lower()
            .replace({"nan": "", "none": "", "unknown": ""})
        )
        mode = mode[mode != ""]
        mode_s = str(mode.value_counts().index[0]) if len(mode) else ""
        n_ag = int((m3 == 0).sum())
        n_ant = int((m3 == 1).sum())
        n_in = int((m3 == 2).sum())
        n_ign = int((m3 < 0).sum())
        n_unk = int(oc_unk.loc[g.index].sum())
        if bool(oc_unk.loc[g.index].all()):
            still_full_unk.append(proto)
        if "SMILES" in g.columns:
            sm_ag = int(g.loc[m3 == 0, "SMILES"].nunique()) if n_ag else 0
            sm_ant = int(g.loc[m3 == 1, "SMILES"].nunique()) if n_ant else 0
            sm_in = int(g.loc[m3 == 2, "SMILES"].nunique()) if n_in else 0
            logging.info(
                "  %s (Mode=%s): curves agonist=%s antagonist=%s inactive=%s ignored=%s "
                "(outcome_unknown_rows=%s); unique SMILES agonist=%s antagonist=%s inactive=%s",
                proto,
                mode_s or "?",
                f"{n_ag:,}",
                f"{n_ant:,}",
                f"{n_in:,}",
                f"{n_ign:,}",
                f"{n_unk:,}",
                f"{sm_ag:,}",
                f"{sm_ant:,}",
                f"{sm_in:,}",
            )
        else:
            logging.info(
                "  %s (Mode=%s): curves agonist=%s antagonist=%s inactive=%s ignored=%s "
                "(outcome_unknown_rows=%s)",
                proto,
                mode_s or "?",
                f"{n_ag:,}",
                f"{n_ant:,}",
                f"{n_in:,}",
                f"{n_ign:,}",
                f"{n_unk:,}",
            )
    if still_full_unk:
        logging.warning(
            "  %s former-unknown mech protocol(s) still have all Assay_outcome unknown "
            "(mech3 stays -1; no CC2 imputation): %s",
            f"{len(still_full_unk):,}",
            ", ".join(still_full_unk),
        )


def compute_branch_label_arrays_outcome_only(
    df: pd.DataFrame,
    *,
    emit_mode_warnings: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Same ``Mode`` routing as :func:`compute_branch_label_arrays`, but **reference labels from ``outcome_collapsed`` only**.

    Used for evaluation on replicates or curves whose ``Curve_class2`` is outside the training whitelist: mechanism
    3-class and non-mechanism 2-class targets follow collapsed outcomes, without requiring CC2 ∈ allowed active/inactive
    sets. Cytotoxic / unknown outcomes still yield ignored mechanism labels (-1).
    """
    n = len(df)
    mech3 = np.full(n, -1, dtype=np.int64)
    nonmech2 = np.full(n, -1, dtype=np.int64)
    branch_is_mech = np.full(n, -1, dtype=np.int64)
    if "Mode" not in df.columns:
        return branch_is_mech, mech3, nonmech2
    mode_s = df["Mode"].fillna("").astype(str).str.strip().str.lower()
    mode_s = mode_s.replace({"nan": "", "none": "", "unknown": "", "na": "", "n/a": "", "null": ""})
    mode_vals = mode_s.values
    is_mech_mode = np.isin(mode_vals, list(MECH_ASSAY_MODES))
    is_non_mech_mode = np.isin(mode_vals, list(NONMECH_ASSAY_MODES))
    has_mode = mode_vals != ""
    n_missing_mode = int((~has_mode).sum())
    n_other_mode = int((has_mode & ~is_mech_mode & ~is_non_mech_mode).sum())
    if emit_mode_warnings:
        if n_missing_mode > 0:
            logging.warning(
                "Mode missing/unknown after normalization for %s/%s rows (%.2f%%); branch_is_mech remains -1 for these rows.",
                f"{n_missing_mode:,}",
                f"{len(df):,}",
                100.0 * float(n_missing_mode) / max(1, len(df)),
            )
        if n_other_mode > 0:
            logging.warning(
                "Mode not in MECH_ASSAY_MODES or NONMECH_ASSAY_MODES for %s rows (%.2f%%); branch_is_mech=-1.",
                f"{n_other_mode:,}",
                100.0 * float(n_other_mode) / max(1, len(df)),
            )
    branch_is_mech[has_mode & is_mech_mode] = 1
    branch_is_mech[has_mode & is_non_mech_mode] = 0

    if "outcome_collapsed" not in df.columns:
        return branch_is_mech, mech3, nonmech2

    oc = df["outcome_collapsed"].fillna("unknown").astype(str).str.strip().str.lower()
    bm = branch_is_mech == 1
    mode_ag = mode_vals == "agonist"
    mode_ant = mode_vals == "antagonist"
    # 3-class Mode-masked: mismatched agonist/antagonist stay -1.
    mech3[bm & mode_ag & oc.eq("agonist")] = 0
    mech3[bm & mode_ant & oc.eq("antagonist")] = 1
    mech3[bm & oc.eq("inactive")] = 2
    # cytotoxic / unknown / Mode-mismatched: leave -1

    bn = branch_is_mech == 0
    nonmech2[bn & oc.eq("inactive")] = _BR_NONMECH_INACTIVE
    nonmech2[bn & (oc.eq("agonist") | oc.eq("antagonist") | oc.eq("cytotoxic"))] = _BR_NONMECH_ACTIVE

    return branch_is_mech, mech3, nonmech2


def curve_class2_in_set(cc: np.ndarray, allowed: frozenset) -> np.ndarray:
    """Element-wise Curve_class2 membership for Tox21 discrete classes (float-safe)."""
    cc = np.atleast_1d(np.asarray(cc, dtype=np.float64))
    out = np.zeros(cc.shape[0], dtype=bool)
    for v in allowed:
        out |= np.isclose(cc, float(v), rtol=0, atol=1e-5)
    return out


def _curve_class2_series_in_set(s: pd.Series, allowed: frozenset) -> pd.Series:
    """Vectorized membership for a Series of Curve_class2 values."""
    cc = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64)
    m = np.zeros(len(cc), dtype=bool)
    for v in allowed:
        m |= np.isclose(cc, float(v), rtol=0, atol=1e-5)
    return pd.Series(m, index=s.index)


def majority_representative_curve_class2(cc_series: pd.Series) -> float:
    """Most frequent canonical Curve_class2 among replicates (ties broken deterministically)."""
    s = pd.to_numeric(cc_series, errors="coerce").dropna()
    if s.empty:
        return float(np.nan)

    def _canon(x: float) -> float:
        for v in sorted(ALLOWED_CURVE_CLASS2_FOR_AGG, key=lambda t: (abs(t), t)):
            if np.isclose(x, float(v), rtol=0, atol=1e-5):
                return float(v)
        return float(x)

    keys = [_canon(float(x)) for x in s]
    cnt = Counter(keys)
    max_c = max(cnt.values())
    candidates = [k for k, v in cnt.items() if v == max_c]
    return float(min(candidates, key=lambda t: (abs(t), t)))


def sign_majority_replicate_subset(allowed: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Choose replicates to pool for one (SMILES, Protocol_name).

    **Inactive CC2 (±4, ``CC2_NONMECH_INACTIVE``): consensus only** — **every** replicate must be inactive
    (magnitude-4 flat). If any replicate is active CC2, this pair cannot be aggregated as inactive; if the
    replicate counts would favor inactive but the group is mixed, the pair is **dropped**.

    **Active CC2** (``CC2_NONMECH_ACTIVE``): (i) if **all** replicates are active, pool = actives; (ii) if a strict
    **count** majority favors active over inactive, pool = active replicates only; then **sign (+ vs −)**
    majority within that pool; ties → drop.

    **Sign (+ vs -)** applies to the chosen pool (active path or unanimous inactive). Ties → drop.

    Replicates are already restricted to ``ALLOWED_CURVE_CLASS2_FOR_AGG``.

    Returns:
        Sub-dataframe for mean dose-response pooling, or None to drop the pair.
    """
    if allowed is None or len(allowed) == 0:
        return None
    cc = pd.to_numeric(allowed["Curve_class2"], errors="coerce")
    is_a = _curve_class2_series_in_set(allowed["Curve_class2"], CC2_NONMECH_ACTIVE)
    is_i = _curve_class2_series_in_set(allowed["Curve_class2"], CC2_NONMECH_INACTIVE)
    active_rep = allowed.loc[is_a & cc.notna()].copy()
    inactive_rep = allowed.loc[is_i & cc.notna()].copy()

    n_a, n_i = len(active_rep), len(inactive_rep)
    if n_a == 0 and n_i == 0:
        return None

    def _majority_side(sub: pd.DataFrame) -> Optional[pd.DataFrame]:
        if len(sub) == 0:
            return None
        c = pd.to_numeric(sub["Curve_class2"], errors="coerce")
        pos = int((c > 0).sum())
        neg = int((c < 0).sum())
        if pos > neg:
            return sub.loc[c > 0]
        if neg > pos:
            return sub.loc[c < 0]
        return None

    # Unanimous inactive: all replicates are ±4 only — then sign majority between +4 and -4.
    if n_a == 0 and n_i >= 1:
        return _majority_side(inactive_rep)

    # Unanimous active: no inactive replicates.
    if n_i == 0 and n_a >= 1:
        return _majority_side(active_rep)

    # Mixed: inactive consensus impossible unless we only take active side when actives win.
    if n_a > n_i:
        return _majority_side(active_rep)

    if n_i > n_a:
        # Would need all-inactive consensus; presence of any active replicate forbids this.
        return None

    # n_a == n_i >= 1: tie on counts
    return None


def filter_allowed_curve_class2(df, allowed=None):
    """Keep only rows whose Curve_class2 is in the allowed set; drop all other assay dose-response data."""
    if allowed is None:
        allowed = ALLOWED_CURVE_CLASS2_FOR_AGG
    if "Curve_class2" not in df.columns:
        logging.warning("Curve_class2 not in dataframe; returning df unchanged.")
        return df
    df = df.copy()
    df["Curve_class2"] = pd.to_numeric(df["Curve_class2"], errors="coerce")
    mask = df["Curve_class2"].apply(lambda x: x in allowed if pd.notna(x) else False)
    n_before = len(df)
    df = df.loc[mask].reset_index(drop=True)
    n_dropped = n_before - len(df)
    if n_dropped > 0:
        logging.info(
            f"Filtered to allowed Curve_class2: kept {len(df):,} rows, dropped {n_dropped:,}."
        )
    return df


def aggregate_outcome(outcome_series):
    """Aggregate replicate-level ``outcome_collapsed`` (or raw Assay_outcome strings) to one curve label.

    Uses ``model.resolve_aggregated_outcome_from_collapsed`` with ``ProtocolConfig.OUTCOME_AGGREGATION_MODE``.
    See config comments for ``plurality``, ``consensus_inactive_ignore_inactive_for_active``,
    ``consensus_active_majority_clear_active``.

    Full ``canonical`` list (including unknown) is passed to ``resolve_aggregated_outcome_from_collapsed``.
    """
    outcomes = outcome_series.dropna()
    if outcomes.empty:
        return np.nan

    canonical = [collapse_outcome(s) for s in outcomes]
    mode = str(getattr(ProtocolConfig, "OUTCOME_AGGREGATION_MODE", "plurality")).strip().lower()
    return _assay_model.resolve_aggregated_outcome_from_collapsed(canonical, mode)


def aggregate_curves(df):
    """Aggregate replicate assays into one curve per (SMILES, Protocol_name).

    When ``OUTCOME_AGGREGATION_MODE`` is consensus, numeric pooling matches ``aggregate_curves_allowed_cc2``.
    """
    resp_cols = [f"DATA{i}" for i in range(15)]
    conc_cols = [f"CONC{i}" for i in range(15)]

    numeric_cols = resp_cols + conc_cols
    df = df.copy()
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

    agg_mode = str(getattr(ProtocolConfig, "OUTCOME_AGGREGATION_MODE", "plurality")).strip().lower()
    rows = []
    for (smi, proto), grp in df.groupby(["SMILES", "Protocol_name"]):
        canonical = [
            collapse_outcome(r.get("outcome_collapsed", r.get("Assay_outcome")))
            for _, r in grp.iterrows()
        ]
        final_oc = _assay_model.resolve_aggregated_outcome_from_collapsed(canonical, agg_mode)
        mask = _assay_model.replicate_mask_for_curve_aggregation(canonical, final_oc, agg_mode)
        sub = grp.iloc[np.flatnonzero(mask)] if mask.any() else grp
        row = {"SMILES": smi, "Protocol_name": proto}
        row["Tox21_id"] = grp["Tox21_id"].iloc[0]
        for col in resp_cols:
            row[col] = sub[col].mean()
        for col in conc_cols:
            row[col] = sub[col].iloc[0]
        row["outcome_collapsed"] = final_oc
        if "AC50" in sub.columns:
            ac50 = pd.to_numeric(sub["AC50"], errors="coerce")
            valid = ac50 > 0
            if valid.any():
                row["ac50_log"] = float(np.mean(np.log10(ac50[valid].values.astype(np.float64))))
                row["AC50"] = np.power(10.0, row["ac50_log"])
            else:
                row["ac50_log"] = np.nan
                row["AC50"] = np.nan
        else:
            row["AC50"] = np.nan
            row["ac50_log"] = np.nan
        if "Curve_class2" in sub.columns:
            ccv = pd.to_numeric(sub["Curve_class2"], errors="coerce").dropna()
            if len(ccv) > 0:
                modes = ccv.mode()
                row["Curve_class2"] = float(modes.iloc[0])
            else:
                row["Curve_class2"] = float("nan")
        for col in ASSAY_METADATA_COLS:
            if col in sub.columns:
                row[col] = sub[col].iloc[0]
        rows.append(row)
    agg_result = pd.DataFrame(rows)
    return agg_result


def aggregate_curves_allowed_cc2(df, allowed_cc2=None):
    """Aggregate one curve per (SMILES, Protocol_name) using only replicates with Curve_class2 in allowed_cc2.

    Replicate selection (see ``sign_majority_replicate_subset``): **inactive** curves require **consensus** —
    every replicate must be inactive CC2 (±4). **Active** paths use count majority or unanimous actives, then
    sign (+ vs -). Pair-level ``Curve_class2`` is **majority representative** among the final subset.

    Pairs are dropped on mixed active/inactive when inactive cannot be unanimous, count ties, sign ties, or no allowed replicate.
    """
    if allowed_cc2 is None:
        allowed_cc2 = ALLOWED_CURVE_CLASS2_FOR_AGG
    resp_cols = [f"DATA{i}" for i in range(15)]
    conc_cols = [f"CONC{i}" for i in range(15)]
    numeric_cols = resp_cols + conc_cols
    df = df.copy()
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    df["Curve_class2"] = pd.to_numeric(df["Curve_class2"], errors="coerce")
    if "Mode" in df.columns:
        # Mech Mode×sign + non-mech magnitude whitelist (incl. optional ±5).
        df["_allowed_cc2"] = df.apply(
            lambda r: _cc2_in_allowed(r["Curve_class2"], allowed_cc2_for_mode(r.get("Mode"), allowed_cc2)),
            axis=1,
        )
    else:
        df["_allowed_cc2"] = df["Curve_class2"].apply(
            lambda x: _cc2_in_allowed(x, allowed_cc2) if pd.notna(x) else False
        )

    agg_mode = str(getattr(ProtocolConfig, "OUTCOME_AGGREGATION_MODE", "plurality")).strip().lower()

    rows = []
    n_tie_drop = 0
    for (smi, proto), grp in df.groupby(["SMILES", "Protocol_name"]):
        allowed = grp.loc[grp["_allowed_cc2"]]
        if len(allowed) == 0:
            continue
        sub = sign_majority_replicate_subset(allowed)
        if sub is None or len(sub) == 0:
            n_tie_drop += 1
            continue

        canonical = [
            collapse_outcome(r.get("outcome_collapsed", r.get("Assay_outcome")))
            for _, r in sub.iterrows()
        ]
        final_oc = _assay_model.resolve_aggregated_outcome_from_collapsed(canonical, agg_mode)

        row = {"SMILES": smi, "Protocol_name": proto}
        row["Tox21_id"] = sub["Tox21_id"].iloc[0]
        for col in resp_cols:
            row[col] = sub[col].mean()
        for col in conc_cols:
            row[col] = sub[col].iloc[0]
        # Average AC50 across replicates in log space (mean(log10(AC50))) for consistency with log-space loss
        if "ac50_log" in sub.columns:
            ac50_log_vals = pd.to_numeric(sub["ac50_log"], errors="coerce")
            valid_log = np.isfinite(ac50_log_vals)
            if valid_log.any():
                row["ac50_log"] = ac50_log_vals[valid_log].mean()
                row["AC50"] = np.power(10.0, row["ac50_log"])
            else:
                row["ac50_log"] = np.nan
                row["AC50"] = np.nan
        elif "AC50" in sub.columns:
            ac50 = pd.to_numeric(sub["AC50"], errors="coerce")
            valid = ac50 > 0
            if valid.any():
                log_vals = np.log10(ac50[valid].values)
                row["ac50_log"] = np.mean(log_vals)
                row["AC50"] = np.power(10.0, row["ac50_log"])
            else:
                row["ac50_log"] = np.nan
                row["AC50"] = np.nan
        else:
            row["AC50"] = np.nan
            row["ac50_log"] = np.nan
        row["outcome_collapsed"] = final_oc
        row["Curve_class2"] = majority_representative_curve_class2(sub["Curve_class2"])
        for col in ASSAY_METADATA_COLS:
            if col in allowed.columns:
                row[col] = allowed[col].iloc[0]
        rows.append(row)

    agg_result = pd.DataFrame(rows)
    if not agg_result.empty:
        if "ac50_log" in agg_result.columns:
            pass
        elif "AC50" in agg_result.columns:
            ac50 = pd.to_numeric(agg_result["AC50"], errors="coerce")
            ac50_log = np.full_like(ac50, np.nan, dtype=np.float64)
            pos = ac50 > 0
            ac50_log[pos] = np.log10(ac50[pos])
            agg_result["ac50_log"] = ac50_log
        else:
            agg_result["ac50_log"] = np.nan
    if not agg_result.empty:
        logging.info(
            f"  aggregate_curves_allowed_cc2: {len(agg_result):,} (SMILES, Protocol) after active/inactive majority "
            f"then sign-majority; representative CC2 (not mean); dropped {n_tie_drop:,} pairs. Allowed set: {allowed_cc2}."
        )
    return agg_result


def collapse_outcome(outcome_str):
    """Collapse Assay_outcome strings to three mechanism classes + inactive + unknown.

    Inconclusive variants map to 'unknown' (not trained). No separate inconclusive class.
    Returns one of: 'agonist', 'antagonist', 'cytotoxic', 'inactive', 'unknown'.

    Must match ``model.collapse_outcome`` and ``config.OUTCOME_CANONICAL_ORDER`` (branch /
    backbone outcome logits use the same 0–3 index order).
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


# Single source of truth for outcome indices; must match config.OUTCOME_CANONICAL_ORDER.
OUTCOME_STR_TO_IDX = {s: i for i, s in enumerate(OUTCOME_CANONICAL_ORDER)}
OUTCOME_LABEL_NAMES = {i: name for i, name in enumerate(OUTCOME_CANONICAL_ORDER)}
OUTCOME_LABELS = list(range(len(OUTCOME_CANONICAL_ORDER)))


def get_flat_outcome_label(outcome):
    """Map outcome_collapsed to 0–3 or -1 (ignored / not trained).

    Missing values, empty string, ``"unknown"`` (including from ``aggregate_outcome`` ties), and unrecognized
    strings map to -1.
    """
    if pd.isna(outcome) or str(outcome).strip() == "":
        return -1
    s = str(outcome).strip().lower()
    if s == "unknown":
        return -1
    return OUTCOME_STR_TO_IDX.get(s, -1)


def log_branch_level_label_distribution(df: pd.DataFrame) -> None:
    """Log branch routing and mechanism 3-class / ``nonmech2`` counts (same construction as branch training labels)."""
    logging.info("\n" + "=" * 70)
    logging.info(
        "BRANCH-LEVEL LABEL DISTRIBUTION (per chemical × protocol, one row per aggregated sample; Mode → branch)"
    )
    logging.info("=" * 70)
    if "outcome_label" not in df.columns:
        logging.info("  (outcome_label missing; skip distribution block)")
        return
    if "Mode" not in df.columns:
        logging.info("  Mode absent — flat outcome_label reference counts:")
        for k, name in OUTCOME_LABEL_NAMES.items():
            logging.info(f"    {name:10s}: {(df['outcome_label'] == k).sum():,}")
        logging.info(f"    {'unknown':10s}: {(df['outcome_label'] == -1).sum():,}")
        return

    br, m3, n2 = compute_branch_label_arrays(df, emit_mode_warnings=False)
    ntot = len(df)
    logging.info(f"  Total rows: {ntot:,}")
    logging.info(
        "  Branch routing: mechanism=%s non-mechanism=%s unknown=%s",
        f"{int((br == 1).sum()):,}",
        f"{int((br == 0).sum()):,}",
        f"{int((br == -1).sum()):,}",
    )
    m = br == 1
    nm = br == 0
    mech_names = ("agonist", "antagonist", "inactive")
    if m.any():
        logging.info("  --- Mechanism branch (mech3_label; 3-class Mode-masked, cytotoxic → -1) ---")
        for k, name in enumerate(mech_names):
            logging.info(f"    {name:12s} (class {k}): {int((m3[m] == k).sum()):,}")
        logging.info(f"    {'unlabeled':12s} (-1): {int((m3[m] == -1).sum()):,}")
    else:
        logging.info("  --- Mechanism branch: no rows ---")
    if nm.any():
        logging.info("  --- Non-mechanism branch (nonmech2_label) ---")
        logging.info(f"    {'active':12s} (0): {int((n2[nm] == _BR_NONMECH_ACTIVE).sum()):,}")
        logging.info(f"    {'inactive':12s} (1): {int((n2[nm] == _BR_NONMECH_INACTIVE).sum()):,}")
        logging.info(f"    {'unlabeled':12s} (-1): {int((n2[nm] == -1).sum()):,}")
    else:
        logging.info("  --- Non-mechanism branch: no rows ---")


def prepare_flat_outcome_labels(df):
    """Map outcome_collapsed → integer outcome_label (flat 4-class; same collapse as bi_ema).

    outcome_label: 0=inactive, 1=agonist, 2=antagonist, 3=cytotoxic, -1=unknown/ignored.
    """
    df = df.copy()
    df["outcome_label"] = df["outcome_collapsed"].apply(get_flat_outcome_label)

    log_branch_level_label_distribution(df)

    return df


class FocalLoss(nn.Module):
    """Focal Loss to handle extreme class imbalance."""
    def __init__(self, alpha=None, gamma=2.0, ignore_index=-1):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.ignore_index = ignore_index
    
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(
            inputs, targets, 
            reduction='none', 
            ignore_index=self.ignore_index
        )
        pt = torch.exp(-ce_loss)
        
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.alpha is not None:
            valid_targets = targets.clamp(min=0)
            alpha_t = self.alpha[valid_targets]
            focal_loss = alpha_t * focal_loss
        
        return focal_loss.mean()


def compute_outcome_class_weights(train_df, emphasis_active=1.0, max_weight=10.0):
    """Compute class weights for 4-class outcome (0=inactive, 1=agonist, 2=antagonist, 3=cytotoxic). Ignores -1."""
    valid = train_df['outcome_label'] >= 0
    counts = train_df.loc[valid, 'outcome_label'].value_counts()
    weights = torch.zeros(4, dtype=torch.float32)
    for k in range(4):
        c = counts.get(k, 1)
        weights[k] = c ** (-0.5)
    weights = weights / weights.mean()
    if emphasis_active != 1.0:
        weights[1] *= emphasis_active
        weights[2] *= emphasis_active
        weights[3] *= emphasis_active
    weights = torch.clamp(weights, max=max_weight)
    names = {i: n for i, n in enumerate(OUTCOME_CANONICAL_ORDER)}
    logging.info("\n✅ Outcome class weights (4-class, indices match model.py Assay_outcome):")
    for k in range(4):
        logging.info(f"  {names[k]:12s}: count={int(counts.get(k, 0)):6d}  weight={weights[k]:.3f}")
    return weights


class ProtocolSpecificStudentModel(nn.Module):
    """Student model: mean-pool(ChemBERTa) + protocol_emb concatenation → MLP (no cross-attention).
    When use_cls_concat_teacher=True (teacher type cls), adds a fixed
    ``Linear(concat(mean-pool ChemBERTa, assay CLS) → cls_dim)`` for distillation
    targets on cache miss (same init as ``_build_cls_teacher_cache``).

    Optional ``assay_metadata_vocab_sizes``: per-field vocab sizes for
    Target_category, Cell_type, Mode, Technology, is_ratio (same categoricals as model.py assay backbone).
    Embeddings are summed with ``protocol_emb`` before concat with h_chem (mirrors assay_ctx sum in the backbone).
    """

    def __init__(
        self,
        chem_model_name,
        num_protocols,
        cls_dim=768,
        hidden_dim=512,
        dropout=0.1,
        freeze_chemberta=True,
        unfreeze_top_n=0,
        use_cls_concat_teacher=False,
        assay_metadata_vocab_sizes: Optional[Dict[str, int]] = None,
    ):
        super().__init__()

        self._unfreeze_top_n = int(unfreeze_top_n) if unfreeze_top_n else 0
        self.tokenizer, self.chemberta = load_chemberta_pair(chem_model_name)

        self._apply_chemberta_freeze(freeze_chemberta)

        chem_dim = self.chemberta.config.hidden_size

        self.protocol_emb = nn.Embedding(num_protocols, chem_dim)
        self._meta_field_order = ASSAY_METADATA_COLS
        self.assay_meta_embs = None
        if assay_metadata_vocab_sizes is not None:
            for k in self._meta_field_order:
                if k not in assay_metadata_vocab_sizes:
                    raise ValueError(f"assay_metadata_vocab_sizes missing {k!r}")
            self.assay_meta_embs = nn.ModuleDict(
                {k: nn.Embedding(int(assay_metadata_vocab_sizes[k]), chem_dim) for k in self._meta_field_order}
            )
        # No cross-attention: encode_cls uses mean_pool(chem) || (protocol + metadata sum)
        joint_input_dim = 2 * chem_dim
        self.cls_projector = nn.Sequential(
            nn.Linear(joint_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, cls_dim),
        )
        # Fixed teacher fuse for TEACHER_TYPE=cls cache-miss fallback (same init as cache builder).
        self.cls_teacher_projection = (
            make_cls_concat_projection(chem_dim, cls_dim, cls_dim) if use_cls_concat_teacher else None
        )

        # Flat 4-class outcome head: inactive, agonist, antagonist, cytotoxic
        self.outcome_head = nn.Sequential(
            nn.Linear(cls_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 4),
        )
        self.head_ac50 = nn.Linear(cls_dim, 1)  # AC50 regression (log10 scale)

    def _apply_chemberta_freeze(self, freeze, unfreeze_top_n=None):
        """Freeze all ChemBERTa params, or unfreeze all / only top N encoder layers."""
        n = (unfreeze_top_n if unfreeze_top_n is not None else self._unfreeze_top_n) or 0
        for p in self.chemberta.parameters():
            p.requires_grad = False
        if freeze:
            self.freeze_chemberta = True
            self.chemberta.eval()
        else:
            self.freeze_chemberta = False
            if n > 0 and hasattr(self.chemberta, 'encoder') and hasattr(self.chemberta.encoder, 'layer'):
                for layer in self.chemberta.encoder.layer[-n:]:
                    for p in layer.parameters():
                        p.requires_grad = True
            else:
                for p in self.chemberta.parameters():
                    p.requires_grad = True
            self.chemberta.train()

    def set_chemberta_freeze(self, freeze):
        """Dynamically freeze/unfreeze ChemBERTa (uses CHEMBERTA_UNFREEZE_TOP_N when unfreezing)."""
        self._apply_chemberta_freeze(freeze)

    def _encode_assay_side(self, protocol_idx: torch.Tensor, assay_meta_idxs: Optional[torch.Tensor]) -> torch.Tensor:
        """protocol_emb + sum(metadata embs), each (B, chem_dim) — same idea as assay_ctx in model.py."""
        e = self.protocol_emb(protocol_idx)
        if self.assay_meta_embs is None or assay_meta_idxs is None:
            return e
        for i, field in enumerate(self._meta_field_order):
            e = e + self.assay_meta_embs[field](assay_meta_idxs[:, i])
        return e

    def encode_cls(self, smiles_list, protocol_idx, assay_meta_idxs: Optional[torch.Tensor] = None):
        """Encode (chemical, protocol) → z_student via mean_pool(ChemBERTa) concat assay side, then MLP."""
        if isinstance(smiles_list, str):
            smiles_list = [smiles_list]

        smiles_list = [s.strip() for s in smiles_list]

        tokens = self.tokenizer(
            smiles_list,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
            return_attention_mask=True,
        ).to(protocol_idx.device)

        if self.freeze_chemberta:
            with torch.no_grad():
                chem_out = self.chemberta(**tokens)
        else:
            chem_out = self.chemberta(**tokens)

        attention_mask = tokens["attention_mask"]
        mask_expanded = attention_mask.unsqueeze(-1).expand(chem_out.last_hidden_state.size()).float()
        sum_embeddings = torch.sum(chem_out.last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(attention_mask.sum(dim=1, keepdim=True), min=1e-9).float()
        h_chem = sum_embeddings / sum_mask

        e_side = self._encode_assay_side(protocol_idx, assay_meta_idxs)
        joint = torch.cat([h_chem, e_side], dim=-1)
        z_student = self.cls_projector(joint)
        return z_student

    def encode_cls_from_chem(self, h_chem_batch, protocol_idx, assay_meta_idxs: Optional[torch.Tensor] = None):
        """Encode from precomputed h_chem (e.g. from cache). h_chem_batch: (B, chem_dim)."""
        e_side = self._encode_assay_side(protocol_idx, assay_meta_idxs)
        joint = torch.cat([h_chem_batch, e_side], dim=-1)
        return self.cls_projector(joint)

    def forward(self, smiles_list, protocol_idx, h_chem_cache=None, assay_meta_idxs: Optional[torch.Tensor] = None):
        """Forward pass for outcome prediction (flat 4-class) + AC50. If h_chem_cache provided, use it to avoid tokenizer/ChemBERTa forward."""
        if isinstance(smiles_list, str):
            smiles_list = [smiles_list]
        if h_chem_cache is not None:
            device = protocol_idx.device
            _, _, h_chem_batch = get_batch_embeddings_from_cache(h_chem_cache, smiles_list, device)
            z_student = self.encode_cls_from_chem(h_chem_batch, protocol_idx, assay_meta_idxs=assay_meta_idxs)
        else:
            z_student = self.encode_cls(smiles_list, protocol_idx, assay_meta_idxs=assay_meta_idxs)
        outcome_logits = self.outcome_head(z_student)
        ac50_pred = self.head_ac50(z_student).squeeze(-1)
        return outcome_logits, ac50_pred, z_student


def _normalize_chem_embedding_cache_store(store: str) -> str:
    s = str(store or "tokens").strip().lower()
    if s in ("mean", "pooled", "cls", "h_chem"):
        return "mean"
    if s in ("tokens", "token", "full", "hidden"):
        return "tokens"
    raise ValueError(
        f"CHEMBERTA_EMBEDDING_CACHE={store!r}; expected 'tokens' or 'mean'."
    )


def mean_from_cache_entry(ent: dict) -> torch.Tensor:
    """Mean-pooled ChemBERTa vector from a cache entry (mean-only or full tokens)."""
    if ent is None:
        raise KeyError("missing ChemBERTa cache entry")
    if "h_chem" in ent and "hidden" not in ent:
        return ent["h_chem"].detach().float().cpu()
    hidden, mask = ent["hidden"], ent["mask"]
    denom = mask.sum().float().clamp(min=1e-9)
    return ((hidden * mask.unsqueeze(-1).float()).sum(dim=0) / denom).detach().float().cpu()


def compute_chem_embedding_cache(
    chemberta, tokenizer, smiles_list, device, batch_size=32, max_length=512, store="tokens"
):
    """
    Precompute ChemBERTa features for each unique SMILES (CPU).

    ``store="tokens"``: ``{'hidden': (L, chem_dim), 'mask': (L,)}`` (token-level models).
    ``store="mean"``: ``{'h_chem': (chem_dim,)}`` only (CLS teacher + mean-pool student).
    """
    if not smiles_list:
        return {}
    mode = _normalize_chem_embedding_cache_store(store)
    chemberta = chemberta.to(device)
    chemberta.eval()
    cache = {}
    unique_smiles = list(dict.fromkeys(s.strip() for s in smiles_list))
    for start in range(0, len(unique_smiles), batch_size):
        batch_smiles = unique_smiles[start:start + batch_size]
        tokens = tokenizer(
            batch_smiles, padding=True, truncation=True, max_length=max_length,
            return_tensors="pt", return_attention_mask=True,
        )
        tokens = {k: v.to(device) for k, v in tokens.items()}
        with torch.no_grad():
            chem_out = chemberta(**tokens)
        hidden = chem_out.last_hidden_state
        mask = tokens["attention_mask"]
        if mode == "mean":
            mask_f = mask.unsqueeze(-1).float()
            denom = mask.sum(dim=1, keepdim=True).float().clamp(min=1e-9)
            means = (hidden * mask_f).sum(dim=1) / denom
            for i, smi in enumerate(batch_smiles):
                cache[smi] = {"h_chem": means[i].detach().float().cpu().clone()}
        else:
            for i, smi in enumerate(batch_smiles):
                L = int(mask[i].sum().item())
                cache[smi] = {"hidden": hidden[i, :L].cpu().clone(), "mask": mask[i, :L].cpu().clone()}
    logging.info(
        "ChemBERTa embedding cache: store=%s, n_smiles=%s (set CHEMBERTA_EMBEDDING_CACHE at load time).",
        mode,
        f"{len(cache):,}",
    )
    return cache


def _merge_curve_df_with_teacher(full_df_curve, teacher_cls_df, merge_cols, keys=("SMILES", "Protocol_name")):
    """Inner-merge without duplicating overlapping columns.

    If ``full_df_curve`` is the same frame as ``teacher_cls_df`` (or shares ``CLS`` / ``dr_tokens`` / etc.),
    a plain ``merge`` would rename them to ``*_x`` / ``*_y`` and break downstream column checks. When the
    left frame already contains any non-key column from ``merge_cols``, join using **keys only** from the left.
    """
    keys = list(keys)
    if not all(k in teacher_cls_df.columns for k in keys):
        return full_df_curve.merge(teacher_cls_df[merge_cols], on=keys, how="inner")
    if not all(k in full_df_curve.columns for k in keys):
        return full_df_curve.merge(teacher_cls_df[merge_cols], on=keys, how="inner")
    overlap = (set(merge_cols) & set(full_df_curve.columns)) - set(keys)
    if overlap:
        left = full_df_curve[keys].drop_duplicates()
        return left.merge(teacher_cls_df[merge_cols], on=keys, how="inner")
    return full_df_curve.merge(teacher_cls_df[merge_cols], on=keys, how="inner")


def _build_bi_mean_teacher_cache(full_df_curve, teacher_cls_df, h_chem_cache, cls_dim):
    """concat(mean(C), mean(D)) per (smiles, protocol) for bi/mean teacher.
    When dr_valid_mask is present, masked dose-response positions are excluded from mean(D)."""
    teacher_cols = ["SMILES", "Protocol_name", "dr_tokens"]
    if "dr_valid_mask" in teacher_cls_df.columns:
        teacher_cols.append("dr_valid_mask")
    merge_cols = [c for c in teacher_cols if c in teacher_cls_df.columns]
    merged = _merge_curve_df_with_teacher(full_df_curve, teacher_cls_df, merge_cols)
    if merged.empty or "dr_tokens" not in merged.columns:
        return {}
    chem_dim = int(mean_from_cache_entry(next(iter(h_chem_cache.values()))).shape[-1])
    cache = {}
    for idx in range(len(merged)):
        row = merged.iloc[idx]
        smi = str(row["SMILES"]).strip()
        proto = row["Protocol_name"]
        if smi not in h_chem_cache:
            continue
        mean_c = mean_from_cache_entry(h_chem_cache[smi])
        dr = np.asarray(row["dr_tokens"])
        if hasattr(dr, "shape") and len(dr.shape) >= 2:
            dr_t = torch.from_numpy(dr).float()
            # Use dr_valid_mask so masked dose-response positions are excluded from mean (masked learning).
            if "dr_valid_mask" in row and row["dr_valid_mask"] is not None and not (isinstance(row["dr_valid_mask"], float) and np.isnan(row["dr_valid_mask"])):
                vm = torch.from_numpy(np.asarray(row["dr_valid_mask"])).bool().reshape(-1)
                L = min(dr_t.size(0), vm.size(0))
                dr_t, vm = dr_t[:L], vm[:L]
                m = vm.unsqueeze(-1).float()
                mean_d = (dr_t * m).sum(dim=0) / m.sum().clamp(min=1e-9)
            else:
                mean_d = dr_t.mean(dim=0)
        else:
            mean_d = torch.from_numpy(np.asarray(dr)).float()
        dr_dim = mean_d.shape[-1]
        if dr_dim != chem_dim:
            if dr_dim >= chem_dim:
                mean_d = mean_d[:chem_dim]
            else:
                mean_d = F.pad(mean_d, (0, chem_dim - dr_dim))
        raw = torch.cat([mean_c, mean_d], dim=-1)
        if raw.shape[-1] >= cls_dim:
            half = cls_dim // 2
            emb = torch.cat([mean_c[:half], mean_d[:cls_dim - half]], dim=-1)
        else:
            emb = F.pad(raw, (0, cls_dim - raw.shape[-1]))
        cache[(smi, proto)] = emb
    return cache


def _build_fusion_teacher_cache(full_df_curve, teacher_cls_df, h_chem_cache, cls_dim, device, chem_dim, dr_dim, batch_size=128):
    """Run FusionTeacher on 100% data (no checkpoint); cache concat(mean(C'), mean(D')) per (smiles, protocol).
    Masked dose-response positions (dr_valid_mask=False) are excluded from attention and from mean pooling."""
    teacher_cols = ["SMILES", "Protocol_name", "dr_tokens"]
    if "dr_valid_mask" in teacher_cls_df.columns:
        teacher_cols.append("dr_valid_mask")
    merge_cols = [c for c in teacher_cols if c in teacher_cls_df.columns]
    merged = _merge_curve_df_with_teacher(full_df_curve, teacher_cls_df, merge_cols)
    if merged.empty or "dr_tokens" not in merged.columns:
        return {}
    fusion = FusionTeacher(
        chem_dim=chem_dim,
        dr_dim=dr_dim,
        dr_len=15,
        cls_dim=cls_dim,
        hidden_dim=getattr(ProtocolConfig, "HIDDEN_DIM", 1024),
        num_heads=8,
        dropout=getattr(ProtocolConfig, "DROPOUT", 0.15),
        num_layers=2,
        with_outcome_heads=False,
    ).to(device)
    fusion.eval()
    cache = {}
    for start in range(0, len(merged), batch_size):
        end = min(start + batch_size, len(merged))
        batch_df = merged.iloc[start:end]
        smiles_list = [str(s).strip() for s in batch_df["SMILES"].tolist()]
        if any(s not in h_chem_cache for s in smiles_list):
            continue
        C_tokens, c_padding_mask, _ = get_batch_embeddings_from_cache(h_chem_cache, smiles_list, device)
        dr_list = []
        dr_valid_list = []
        for _, row in batch_df.iterrows():
            dr = np.asarray(row["dr_tokens"])
            dr_t = torch.from_numpy(dr).float() if hasattr(dr, "shape") and len(dr.shape) >= 2 else torch.from_numpy(np.asarray(dr)).float().unsqueeze(0)
            if dr_t.dim() == 1:
                dr_t = dr_t.unsqueeze(0)
            dr_list.append(dr_t)
            # dr_valid_mask: True = valid (use), False = masked (excluded from teacher)
            if "dr_valid_mask" in row and row["dr_valid_mask"] is not None and not (isinstance(row["dr_valid_mask"], float) and np.isnan(row["dr_valid_mask"])):
                vm = torch.from_numpy(np.asarray(row["dr_valid_mask"])).bool()
                dr_valid_list.append(vm.unsqueeze(0) if vm.dim() == 1 else vm)
            else:
                dr_valid_list.append(torch.ones(dr_t.size(0), dtype=torch.bool).unsqueeze(0))
        # dr_tokens layout: (seq_len, dim) e.g. (15, 768); use size(0) for length, size(1) for dim
        max_dr = max(d.size(0) for d in dr_list)
        dr_dim_row = dr_list[0].size(-1)
        D_tokens = torch.zeros(len(dr_list), max_dr, dr_dim_row, device=device, dtype=torch.float32)
        dr_valid_mask = torch.zeros(len(dr_list), max_dr, dtype=torch.bool, device=device)
        for i, (d, v) in enumerate(zip(dr_list, dr_valid_list)):
            L = d.size(0)
            D_tokens[i, :L] = d.to(device)
            v_sq = v.to(device).squeeze(0)
            if v_sq.dim() == 0:
                v_sq = v_sq.unsqueeze(0)
            dr_valid_mask[i, :L] = v_sq[:L]
        with torch.no_grad():
            out = fusion(C_tokens, D_tokens, dr_valid_mask=dr_valid_mask, c_padding_mask=c_padding_mask)
        emb = out[0] if isinstance(out, tuple) else out
        for i, (_, row) in enumerate(batch_df.iterrows()):
            cache[(str(row["SMILES"]).strip(), row["Protocol_name"])] = emb[i].cpu().clone()
    return cache


def _build_bi_crossattn_teacher_cache(
    full_df_curve,
    teacher_cls_df,
    h_chem_cache,
    cls_dim,
    device,
    chem_dim,
    dr_dim,
    batch_size=128,
    *,
    bi_teacher: Optional[nn.Module] = None,
):
    """Cache cls_dim bi-teacher embeddings per (smiles, protocol).

    Uses :class:`BidirectionalCrossAttnTeacher` (ChemBERTa token grid × DR token grid). When ``bi_teacher`` is
    provided (e.g. loaded from ``distill_stadalone`` ``bi_teacher_trained.pt``), forwards use those weights;
    otherwise the deterministic random-init singleton is used.
    """
    teacher_cols = ["SMILES", "Protocol_name", "dr_tokens"]
    if "dr_valid_mask" in teacher_cls_df.columns:
        teacher_cols.append("dr_valid_mask")
    merge_cols = [c for c in teacher_cols if c in teacher_cls_df.columns]
    merged = _merge_curve_df_with_teacher(full_df_curve, teacher_cls_df, merge_cols)
    if merged.empty or "dr_tokens" not in merged.columns:
        return {}
    bi_t = bi_teacher if bi_teacher is not None else _shared_bidirectional_crossattn_teacher(
        chem_dim, dr_dim, cls_dim, device
    )
    cache = {}
    for start in range(0, len(merged), batch_size):
        end = min(start + batch_size, len(merged))
        batch_df = merged.iloc[start:end]
        smiles_list = [str(s).strip() for s in batch_df["SMILES"].tolist()]
        if any(s not in h_chem_cache for s in smiles_list):
            continue
        C_tokens, c_padding_mask, _ = get_batch_embeddings_from_cache(h_chem_cache, smiles_list, device)
        dr_list = []
        dr_valid_list = []
        for _, row in batch_df.iterrows():
            dr = np.asarray(row["dr_tokens"])
            dr_t = torch.from_numpy(dr).float() if hasattr(dr, "shape") and len(dr.shape) >= 2 else torch.from_numpy(np.asarray(dr)).float().unsqueeze(0)
            if dr_t.dim() == 1:
                dr_t = dr_t.unsqueeze(0)
            dr_list.append(dr_t)
            if "dr_valid_mask" in row and row["dr_valid_mask"] is not None and not (isinstance(row["dr_valid_mask"], float) and np.isnan(row["dr_valid_mask"])):
                vm = torch.from_numpy(np.asarray(row["dr_valid_mask"])).bool()
                dr_valid_list.append(vm.unsqueeze(0) if vm.dim() == 1 else vm)
            else:
                dr_valid_list.append(torch.ones(dr_t.size(0), dtype=torch.bool).unsqueeze(0))
        max_dr = max(d.size(0) for d in dr_list)
        dr_dim_row = dr_list[0].size(-1)
        D_tokens = torch.zeros(len(dr_list), max_dr, dr_dim_row, device=device, dtype=torch.float32)
        dr_valid_mask = torch.zeros(len(dr_list), max_dr, dtype=torch.bool, device=device)
        for i, (d, v) in enumerate(zip(dr_list, dr_valid_list)):
            L = d.size(0)
            D_tokens[i, :L] = d.to(device)
            v_sq = v.to(device).squeeze(0)
            if v_sq.dim() == 0:
                v_sq = v_sq.unsqueeze(0)
            dr_valid_mask[i, :L] = v_sq[:L]
        with torch.no_grad():
            out = bi_t(C_tokens, D_tokens, dr_valid_mask=dr_valid_mask, c_padding_mask=c_padding_mask)
        emb = out[0] if isinstance(out, tuple) else out
        for i, (_, row) in enumerate(batch_df.iterrows()):
            cache[(str(row["SMILES"]).strip(), row["Protocol_name"])] = emb[i].cpu().clone()
    return cache


def make_cls_concat_projection(
    chem_dim: int,
    assay_cls_dim: int,
    cls_dim: int,
    *,
    device=None,
    dtype=torch.float32,
) -> nn.Linear:
    """``Linear(concat(h_chem, assay_CLS) → cls_dim)`` for ``TEACHER_TYPE=cls``.

    Replaces the old half-slice (384+384) which dropped half of each vector.
    Default path: **fixed** init, not trained — ``z ≈ (P_c h_chem + P_a assay) / sqrt(2)``
    with truncated/padded identities ``P_*``. Co-adapt still uses its own trainable
    :class:`ClsConcatTeacher.proj`.
    """
    chem_dim = int(chem_dim)
    assay_cls_dim = int(assay_cls_dim)
    cls_dim = int(cls_dim)
    proj = nn.Linear(chem_dim + assay_cls_dim, cls_dim, bias=True)
    with torch.no_grad():
        proj.weight.zero_()
        proj.bias.zero_()
        scale = 1.0 / math.sqrt(2.0)
        n_c = min(cls_dim, chem_dim)
        proj.weight[:n_c, :n_c] = torch.eye(n_c, dtype=dtype) * scale
        n_a = min(cls_dim, assay_cls_dim)
        proj.weight[:n_a, chem_dim : chem_dim + n_a] = torch.eye(n_a, dtype=dtype) * scale
    proj.eval()
    for p in proj.parameters():
        p.requires_grad = False
    if device is not None:
        proj = proj.to(device=device, dtype=dtype)
    else:
        proj = proj.to(dtype=dtype)
    return proj


def _build_cls_teacher_cache(full_df_curve, teacher_cls_df, h_chem_cache, cls_dim):
    """``proj(concat(mean-pool ChemBERTa, assay CLS)) → cls_dim`` per (smiles, protocol)."""
    teacher_cols = ["SMILES", "Protocol_name", "CLS"]
    merge_cols = [c for c in teacher_cols if c in teacher_cls_df.columns]
    merged = _merge_curve_df_with_teacher(full_df_curve, teacher_cls_df, merge_cols)
    if merged.empty or "CLS" not in merged.columns:
        return {}
    chem_dim = int(mean_from_cache_entry(next(iter(h_chem_cache.values()))).shape[-1])
    assay_cls_dim = np.asarray(merged.iloc[0]["CLS"]).reshape(-1).shape[0]
    proj = make_cls_concat_projection(chem_dim, assay_cls_dim, cls_dim)
    cache = {}
    with torch.no_grad():
        for idx in range(len(merged)):
            row = merged.iloc[idx]
            smi = str(row["SMILES"]).strip()
            proto = row["Protocol_name"]
            if smi not in h_chem_cache:
                continue
            chem_cls = mean_from_cache_entry(h_chem_cache[smi])
            assay_cls = torch.from_numpy(np.asarray(row["CLS"]).reshape(-1)).float()
            if assay_cls.numel() != assay_cls_dim:
                continue
            emb = proj(torch.cat([chem_cls, assay_cls], dim=-1))
            cache[(smi, proto)] = emb.detach().cpu().float()
    return cache


TEACHER_CACHE_AGG_KEY = -1


def normalize_teacher_embedding_cache_keys(
    cache: Dict[Any, torch.Tensor],
) -> Dict[Tuple[str, str], torch.Tensor]:
    """Convert distill_standalone 3-tuple keys ``(SMILES, Protocol, curve_idx)`` to MC 2-tuple keys."""
    out: Dict[Tuple[str, str], torch.Tensor] = {}
    for key, val in cache.items():
        if not isinstance(key, tuple) or len(key) < 2:
            continue
        smi = str(key[0]).strip()
        proto = str(key[1])
        if len(key) >= 3 and int(key[2]) != TEACHER_CACHE_AGG_KEY:
            continue
        out[(smi, proto)] = val if isinstance(val, torch.Tensor) else torch.as_tensor(val)
    return out


def load_teacher_embedding_cache_pkl(
    path: Union[str, Path],
) -> Dict[Tuple[str, str], torch.Tensor]:
    """Load a pickled teacher embedding cache (2- or 3-tuple keys) for Phase 1 distillation."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(p)
    with open(p, "rb") as f:
        raw = pickle.load(f)
    cache = normalize_teacher_embedding_cache_keys(raw)
    logging.info("Loaded teacher embedding cache from %s (%s pairs)", p, f"{len(cache):,}")
    return cache


def load_trained_bi_crossattn_teacher(
    state_path: Union[str, Path],
    chem_dim: int,
    dr_dim: int,
    cls_dim: int,
    device,
    *,
    dr_len: int = 15,
) -> nn.Module:
    """Load ``bi_teacher_trained.pt`` from ``distill_stadalone.py`` into :class:`BidirectionalCrossAttnTeacher`."""
    p = Path(state_path).expanduser().resolve()
    state = torch.load(p, map_location=device, weights_only=False)
    mod = BidirectionalCrossAttnTeacher(
        chem_dim=int(chem_dim),
        dr_dim=int(dr_dim),
        dr_len=int(dr_len),
        cls_dim=int(cls_dim),
        hidden_dim=int(getattr(ProtocolConfig, "HIDDEN_DIM", 1024)),
        num_heads=8,
        dropout=float(getattr(ProtocolConfig, "DROPOUT", 0.15)),
        with_outcome_heads=False,
    ).to(device)
    incompat = mod.load_state_dict(state, strict=False)
    _log_state_dict_incompat(incompat, label=f"bi teacher ({p.name})")
    mod.eval()
    logging.info("Loaded trained bi (DR) cross-attn teacher from %s", p)
    return mod


def load_trained_text_crossattn_teacher(
    state_path: Union[str, Path],
    chem_dim: int,
    text_dim: int,
    cls_dim: int,
    device,
) -> nn.Module:
    """Load ``text_teacher_trained.pt`` from ``distill_stadalone.py``."""
    p = Path(state_path).expanduser().resolve()
    state = torch.load(p, map_location=device, weights_only=False)
    mod = BidirectionalCrossAttnTeacher(
        chem_dim=int(chem_dim),
        dr_dim=int(text_dim),
        dr_len=int(getattr(ProtocolConfig, "BRANCH_TEXT_TEACHER_MAX_LEN", 256)),
        cls_dim=int(cls_dim),
        hidden_dim=int(getattr(ProtocolConfig, "HIDDEN_DIM", 1024)),
        num_heads=8,
        dropout=float(getattr(ProtocolConfig, "DROPOUT", 0.15)),
        with_outcome_heads=False,
    ).to(device)
    incompat = mod.load_state_dict(state, strict=False)
    _log_state_dict_incompat(incompat, label=f"text teacher ({p.name})")
    mod.eval()
    logging.info("Loaded trained text cross-attn teacher from %s", p)
    return mod


def setup_trained_teacher_caches_for_branch(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    teacher_cls_df: pd.DataFrame,
    h_chem_cache: Optional[dict],
    *,
    chem_dim: int,
    dr_dim: Optional[int],
) -> None:
    """Populate ``ProtocolConfig.TEACHER_EMBEDDING_CACHE`` and ``TEXT_TEACHER_EMBEDDING_CACHE`` once before MC.

    Uses precomputed ``.pkl`` caches when ``TRAINED_*_TEACHER_CACHE_PATH`` are set; else builds from
    ``TRAINED_*_TEACHER_STATE_PATH`` (``distill_stadalone.py`` outputs) or random-init fusion.
    """
    teacher_type_global = getattr(ProtocolConfig, "TEACHER_TYPE", "bi")
    ProtocolConfig.TEACHER_EMBEDDING_CACHE = None
    ProtocolConfig.TEXT_TEACHER_EMBEDDING_CACHE = None
    if h_chem_cache is None:
        return

    full_df_c = None
    bi_cache_pkl = getattr(ProtocolConfig, "TRAINED_BI_TEACHER_CACHE_PATH", None)
    bi_state_pt = getattr(ProtocolConfig, "TRAINED_BI_TEACHER_STATE_PATH", None)

    if teacher_type_global != "none":
        if bi_cache_pkl is not None and Path(bi_cache_pkl).is_file():
            ProtocolConfig.TEACHER_EMBEDDING_CACHE = load_teacher_embedding_cache_pkl(bi_cache_pkl)
            logging.info(
                "  DR teacher: loaded precomputed cache (%s pairs) from %s",
                f"{len(ProtocolConfig.TEACHER_EMBEDDING_CACHE):,}",
                bi_cache_pkl,
            )
        else:
            if bi_state_pt is not None and Path(bi_state_pt).is_file():
                if teacher_type_global != "bi":
                    logging.warning(
                        "TRAINED_BI_TEACHER_STATE_PATH set but TEACHER_TYPE=%s; forcing bi for trained DR teacher.",
                        teacher_type_global,
                    )
                teacher_type_global = "bi"
                ProtocolConfig.TEACHER_TYPE = "bi"
            full_df_c = aggregate_curves_allowed_cc2(
                pd.concat([train_df, val_df, test_df], ignore_index=True)
            )
            full_df_c = prepare_flat_outcome_labels(full_df_c)
            ProtocolConfig.TEACHER_EMBEDDING_CACHE = build_teacher_embedding_cache(
                teacher_type_global,
                full_df_c,
                teacher_cls_df,
                h_chem_cache,
                ProtocolConfig.CLS_DIM,
                device=ProtocolConfig.DEVICE,
                chem_dim=chem_dim,
                dr_dim=dr_dim,
                bi_teacher_state_path=(
                    bi_state_pt if bi_state_pt and Path(bi_state_pt).is_file() else None
                ),
            )
            if bi_state_pt is not None and Path(bi_state_pt).is_file():
                logging.info(
                    "  DR teacher: built cache from trained weights %s (%s pairs)",
                    bi_state_pt,
                    f"{len(ProtocolConfig.TEACHER_EMBEDDING_CACHE):,}",
                )

    text_cache_pkl = getattr(ProtocolConfig, "TRAINED_TEXT_TEACHER_CACHE_PATH", None)
    text_state_pt = getattr(ProtocolConfig, "TRAINED_TEXT_TEACHER_STATE_PATH", None)
    _sm = str(getattr(ProtocolConfig, "BRANCH_STRUCTURE_MODE", "chemberta")).strip().lower().replace("-", "_")
    _chem_text_deploy = _sm in ("chem_text", "crossattn_text", "chem_text_fusion", "chemberta_text")
    if bool(
        getattr(
            ProtocolConfig,
            "PHASE1_CHEM_BIOLINK_TEACHER",
            getattr(
                ProtocolConfig,
                "PHASE1_CHEM_PROTOCOL_TEACHER",
                getattr(ProtocolConfig, "BRANCH_USE_TEXT_TEACHER", False),
            ),
        )
    ) and not _chem_text_deploy:
        if text_cache_pkl is not None and Path(text_cache_pkl).is_file():
            ProtocolConfig.TEXT_TEACHER_EMBEDDING_CACHE = load_teacher_embedding_cache_pkl(
                text_cache_pkl
            )
            logging.info(
                "  Text teacher: loaded precomputed cache (%s pairs) from %s",
                f"{len(ProtocolConfig.TEXT_TEACHER_EMBEDDING_CACHE):,}",
                text_cache_pkl,
            )
        else:
            if full_df_c is None:
                full_df_c = aggregate_curves_allowed_cc2(
                    pd.concat([train_df, val_df, test_df], ignore_index=True)
                )
                full_df_c = prepare_flat_outcome_labels(full_df_c)
            protocol_text_lookup = load_protocol_text_tokens(
                getattr(ProtocolConfig, "BRANCH_TEXT_TEACHER_TOKENS_PATH", None)
            )
            if protocol_text_lookup is not None and len(protocol_text_lookup) > 0:
                text_dim = int(next(iter(protocol_text_lookup.values()))["tokens"].size(-1))
                ProtocolConfig.TEXT_TEACHER_EMBEDDING_CACHE = build_text_teacher_embedding_cache(
                    full_df_c,
                    h_chem_cache,
                    protocol_text_lookup,
                    ProtocolConfig.CLS_DIM,
                    device=ProtocolConfig.DEVICE,
                    chem_dim=chem_dim,
                    text_dim=text_dim,
                    text_teacher_state_path=(
                        text_state_pt if text_state_pt and Path(text_state_pt).is_file() else None
                    ),
                )
                if text_state_pt is not None and Path(text_state_pt).is_file():
                    logging.info(
                        "  Text teacher: built cache from trained weights %s (%s pairs).",
                        text_state_pt,
                        f"{len(ProtocolConfig.TEXT_TEACHER_EMBEDDING_CACHE):,}",
                    )
                elif len(ProtocolConfig.TEXT_TEACHER_EMBEDDING_CACHE) > 0:
                    logging.info(
                        "  Text teacher: built cache (random-init fusion) on %s pairs.",
                        f"{len(ProtocolConfig.TEXT_TEACHER_EMBEDDING_CACHE):,}",
                    )


def _log_state_dict_incompat(incompat, *, label: str) -> None:
    miss = getattr(incompat, "missing_keys", None)
    unexp = getattr(incompat, "unexpected_keys", None)
    if miss:
        logging.warning(
            "%s load_state_dict missing keys (%d, first 10): %s",
            label,
            len(miss),
            miss[:10],
        )
    if unexp:
        logging.warning(
            "%s load_state_dict unexpected keys (%d, first 10): %s",
            label,
            len(unexp),
            unexp[:10],
        )


def build_teacher_embedding_cache(
    teacher_type,
    full_df_curve,
    teacher_cls_df,
    h_chem_cache,
    cls_dim,
    device=None,
    chem_dim=None,
    dr_dim=None,
    *,
    bi_teacher_state_path: Optional[Union[str, Path]] = None,
):
    """
    Build teacher embedding cache on 100% data. Teacher is constructed (no training) as:
      bi:       :class:`BidirectionalCrossAttnTeacher` over ChemBERTa token grid × DR tokens (then MLP to cls_dim).
      mean:     concat(mean(C), mean(D)) from ChemBERTa tokens and dr_tokens (pooled only; legacy / ablation).
      fusion:   concat(mean(C'), mean(D')) from FusionTeacher self-attention over fused [C; D].
      cls:      Linear(concat(ChemBERTa mean-pool, assay CLS) → cls_dim); fixed full-dim init (not half-slice).
      none:     no cache.

    For ``bi``, pass ``bi_teacher_state_path`` to use weights from ``distill_stadalone.py`` instead of random init.

    Returns dict (smiles, protocol_name) -> tensor (cls_dim,). Used so teacher is fixed before MC iter.
    """
    if teacher_type == "none" or h_chem_cache is None:
        return {}
    if teacher_type == "bi":
        if chem_dim is None or dr_dim is None or device is None:
            return {}
        bi_teacher = None
        if bi_teacher_state_path is not None:
            bi_teacher = load_trained_bi_crossattn_teacher(
                bi_teacher_state_path, chem_dim, dr_dim, cls_dim, device
            )
        return _build_bi_crossattn_teacher_cache(
            full_df_curve,
            teacher_cls_df,
            h_chem_cache,
            cls_dim,
            device,
            chem_dim,
            dr_dim,
            bi_teacher=bi_teacher,
        )
    if teacher_type == "mean":
        return _build_bi_mean_teacher_cache(full_df_curve, teacher_cls_df, h_chem_cache, cls_dim)
    if teacher_type == "fusion":
        if chem_dim is None or dr_dim is None or device is None:
            return {}
        return _build_fusion_teacher_cache(
            full_df_curve, teacher_cls_df, h_chem_cache, cls_dim, device, chem_dim, dr_dim
        )
    if teacher_type == "cls":
        return _build_cls_teacher_cache(full_df_curve, teacher_cls_df, h_chem_cache, cls_dim)
    return {}


def get_batch_embeddings_from_cache(cache, smiles_list, device):
    """Look up cached embeddings for a batch.

    Token cache: returns C_tokens (B, max_L, chem_dim), c_padding_mask (B, max_L), h_chem (B, chem_dim).
    Mean cache (``CHEMBERTA_EMBEDDING_CACHE=mean``): returns ``(None, None, h_chem)``.
    """
    entries = [cache[s.strip()] for s in smiles_list]
    sample = entries[0]
    if "h_chem" in sample and "hidden" not in sample:
        h_chem = torch.stack(
            [e["h_chem"].to(device, non_blocking=True) for e in entries],
            dim=0,
        )
        return None, None, h_chem
    chem_dim = sample["hidden"].size(-1)
    max_L = max(e["hidden"].size(0) for e in entries)
    B = len(entries)
    C_tokens = torch.zeros(B, max_L, chem_dim, dtype=torch.float32, device=device)
    c_padding_mask = torch.ones(B, max_L, dtype=torch.bool, device=device)
    h_chem_list = []
    for i, e in enumerate(entries):
        H, m = e["hidden"], e["mask"]
        L = H.size(0)
        C_tokens[i, :L] = H.to(device, non_blocking=True)
        c_padding_mask[i, :L] = False
        sum_emb = (H * m.unsqueeze(-1).float()).sum(dim=0)
        sum_m = m.sum().float().clamp(min=1e-9)
        h_chem_list.append((sum_emb / sum_m).to(device, non_blocking=True))
    h_chem = torch.stack(h_chem_list, dim=0)
    return C_tokens, c_padding_mask, h_chem


def create_balanced_dataset(df, seed, inactive_ratio=1):
    """
    Per-protocol balance: within each ``Protocol_name``, sample inactive vs active
    (``outcome_label``), then pool all protocols.

    Active = outcome_label in (1,2,3); inactive = outcome_label == 0; -1 excluded.
    inactive_ratio = #inactive / #active per protocol.
    """
    balanced = _balance_per_protocol_then_pool(
        df,
        seed=int(seed),
        inactive_ratio=float(inactive_ratio),
        active_sample_frac=1.0,
        use_cc2=False,
        activity_series=None,
        branch_scope="both",
        branch_is_mech=None,
    )
    logging.info(
        "  create_balanced_dataset seed=%s: pooled rows=%s (per-protocol balance)",
        seed,
        f"{len(balanced):,}",
    )
    return balanced


def _balance_per_protocol_then_pool(
    df: pd.DataFrame,
    *,
    seed: int,
    inactive_ratio: float,
    active_sample_frac: float = 1.0,
    use_cc2: bool,
    activity_series: pd.Series | None = None,
    branch_scope: str = "both",
    branch_is_mech: pd.Series | None = None,
) -> pd.DataFrame:
    """Balance inactive:active inside each ``Protocol_name``, then concatenate."""
    if df is None or df.empty or "Protocol_name" not in df.columns:
        empty = df.iloc[0:0].copy() if df is not None and len(df) else pd.DataFrame()
        return empty

    scope = str(branch_scope or "both").strip().lower()
    if scope not in ("both", "mech", "nonmech"):
        scope = "both"

    work = df
    if branch_is_mech is not None and scope in ("mech", "nonmech"):
        br = pd.to_numeric(branch_is_mech, errors="coerce").fillna(-1).astype(int)
        work = df.loc[br == 1] if scope == "mech" else df.loc[br == 0]

    if work.empty:
        return work.iloc[0:0].copy()

    parts: list[pd.DataFrame] = []
    seed_i = int(seed)
    for proto, g in work.groupby("Protocol_name", sort=False):
        if use_cc2 and activity_series is not None:
            a = activity_series.loc[g.index]
            active_df = g.loc[a == 1]
            inactive_df = g.loc[a == 0]
        else:
            active_df = g.loc[(g["outcome_label"] >= 1) & (g["outcome_label"] <= 3)]
            inactive_df = g.loc[g["outcome_label"] == 0]

        if active_df.empty:
            continue
        parts.append(
            _sample_inactive_for_actives(
                active_df,
                inactive_df,
                seed=seed_i,
                inactive_ratio=inactive_ratio,
                active_sample_frac=active_sample_frac,
                label=str(proto),
            )
        )
        seed_i += 17

    if not parts:
        return work.iloc[0:0].copy()

    balanced = pd.concat(parts, ignore_index=True)
    logging.info(
        "  per-protocol balance scope=%s: %s protocols → pooled rows=%s",
        scope,
        len(parts),
        f"{len(balanced):,}",
    )
    return balanced


def _sample_inactive_for_actives(
    active_df: pd.DataFrame,
    inactive_df: pd.DataFrame,
    *,
    seed: int,
    inactive_ratio: float,
    active_sample_frac: float = 1.0,
    label: str = "",
) -> pd.DataFrame:
    """Keep (optional subsample of) actives + ``inactive_ratio``× as many inactives from ``inactive_df``."""
    if active_df is None or active_df.empty:
        return active_df.iloc[0:0].copy() if active_df is not None else inactive_df.iloc[0:0].copy()
    act = active_df
    if active_sample_frac < 1.0:
        act = act.sample(frac=float(active_sample_frac), random_state=int(seed)).reset_index(drop=True)
    n_act = len(act)
    n_in_take = min(int(n_act * float(inactive_ratio)), len(inactive_df))
    rs = int(seed) + 1
    inactive_sampled = (
        inactive_df.sample(n=n_in_take, random_state=rs) if n_in_take > 0 else inactive_df.iloc[0:0].copy()
    )
    out = pd.concat([act, inactive_sampled], ignore_index=True)
    tag = f" [{label}]" if label else ""
    logging.info(
        "  balance%s: active=%s inactive_sampled=%s (ratio=%.3g, avail_inactive=%s)",
        tag,
        f"{n_act:,}",
        f"{n_in_take:,}",
        float(inactive_ratio),
        f"{len(inactive_df):,}",
    )
    return out


def _split_balanced_pool_by_smiles(
    balanced: pd.DataFrame,
    seed: int,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    *,
    log_prefix: str = "pool→split",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Disjoint train/val/test by SMILES on an already-balanced row pool."""
    if balanced is None or balanced.empty:
        empty = balanced.iloc[0:0].copy() if balanced is not None else pd.DataFrame()
        return empty, empty, empty

    smi = balanced["SMILES"].astype(str).str.strip().unique()
    rng = np.random.default_rng(int(seed) + 2)
    rng.shuffle(smi)
    n_s = len(smi)
    if n_s == 0:
        empty = balanced.iloc[0:0].copy()
        return empty, empty, empty

    if n_s == 1:
        logging.warning(
            "%s: only 1 unique SMILES in pool; all rows → train (no val/test).",
            log_prefix,
        )
        return balanced.copy(), balanced.iloc[0:0].copy(), balanced.iloc[0:0].copy()
    if n_s == 2:
        s_train = {smi[0]}
        s_val = {smi[1]}
        s_test = set()
        smi_col = balanced["SMILES"].astype(str).str.strip()
        train_out = balanced.loc[smi_col.isin(s_train)].copy()
        val_out = balanced.loc[smi_col.isin(s_val)].copy()
        test_out = balanced.loc[smi_col.isin(s_test)].copy()
        logging.info(
            "  %s seed=%s: SMILES=2 → train_rows=%s val=%s test=0",
            log_prefix,
            seed,
            f"{len(train_out):,}",
            f"{len(val_out):,}",
        )
        return train_out, val_out, test_out

    train_cut = int(train_frac * n_s)
    val_cut = int((train_frac + val_frac) * n_s)
    train_cut = max(1, min(train_cut, n_s - 2))
    val_cut = max(train_cut + 1, min(val_cut, n_s - 1))

    s_train = set(smi[:train_cut])
    s_val = set(smi[train_cut:val_cut])
    s_test = set(smi[val_cut:])

    smi_col = balanced["SMILES"].astype(str).str.strip()
    train_out = balanced.loc[smi_col.isin(s_train)].copy()
    val_out = balanced.loc[smi_col.isin(s_val)].copy()
    test_out = balanced.loc[smi_col.isin(s_test)].copy()

    logging.info(
        "  %s seed=%s: SMILES=%s (train/val/test smiles=%s/%s/%s) "
        "→ rows train=%s val=%s test=%s",
        log_prefix,
        seed,
        f"{n_s:,}",
        len(s_train),
        len(s_val),
        len(s_test),
        f"{len(train_out):,}",
        f"{len(val_out):,}",
        f"{len(test_out):,}",
    )
    return train_out, val_out, test_out


def mc_balanced_pool_then_split_smiles(
    full_pool_df: pd.DataFrame,
    seed: int,
    inactive_ratio: float,
    active_sample_frac: float = 1.0,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    *,
    per_protocol: bool = True,
    branch_scope: str = "both",
    # Deprecated alias (ignored when per_protocol is explicit); kept for old callers.
    per_branch: bool | None = None,
):
    """One MC draw: balanced actives+inactives, then disjoint train/val/test by SMILES.

    When ``activity_label_cc2`` is present (e.g. from ``add_branch_labels`` in the branch runner), balancing uses
    **only** that column: 1 = active, 0 = inactive, -1 excluded. Branch runner: mechanism cytotoxic is never active/inactive
    here (``mech3_label=-1``); non-mechanism rows use CC2-only rules. Otherwise fallback: ``outcome_label`` 1–3 vs 0 (legacy; drops unknowns).

    Default ``per_protocol=True``: balance inactive:active **within each** ``Protocol_name``, then pool.
    ``branch_scope``: ``both`` | ``mech`` | ``nonmech`` — limit rows before per-protocol balance (Mode filter when
    ``branch_is_mech`` is present). Branch runner passes ``both`` so pan train stays pan; CE gating uses
    ``BRANCH_TRAIN_LOSS_BRANCHES`` separately.

    ``per_protocol=False``: legacy global balance across the (scoped) pool.

    Inactive count per protocol = min(floor(inactive_ratio * n_actives), available inactives there).
    Split: shuffle unique SMILES, train_frac / (train+val)_frac of n_smiles.
    """
    if per_branch is not None and not per_protocol:
        logging.warning(
            "mc_balanced_pool_then_split_smiles: per_branch=%s is deprecated; use per_protocol instead.",
            per_branch,
        )

    df = full_pool_df
    scope = str(branch_scope or "both").strip().lower()
    if scope not in ("both", "mech", "nonmech"):
        logging.warning("mc_balanced_pool_then_split_smiles: unknown branch_scope=%r; using both.", branch_scope)
        scope = "both"

    use_cc2 = "activity_label_cc2" in df.columns
    if use_cc2:
        a = pd.to_numeric(df["activity_label_cc2"], errors="coerce").fillna(-1).astype(int)
    else:
        a = None

    br_series = None
    if "branch_is_mech" in df.columns:
        br_series = pd.to_numeric(df["branch_is_mech"], errors="coerce").fillna(-1).astype(int)

    if per_protocol:
        balanced = _balance_per_protocol_then_pool(
            df,
            seed=int(seed),
            inactive_ratio=inactive_ratio,
            active_sample_frac=active_sample_frac,
            use_cc2=use_cc2,
            activity_series=a if use_cc2 else None,
            branch_scope=scope,
            branch_is_mech=br_series,
        )
        if balanced.empty:
            logging.warning(
                "mc_balanced_pool_then_split_smiles: per-protocol balance produced no rows (scope=%s).",
                scope,
            )
            empty = df.iloc[0:0].copy()
            return empty, empty, empty
        return _split_balanced_pool_by_smiles(
            balanced,
            seed,
            train_frac=train_frac,
            val_frac=val_frac,
            log_prefix=f"pool→split(per-protocol,{scope})",
        )

    # Global (legacy) balance across the scoped pool.
    work = df
    if br_series is not None and scope in ("mech", "nonmech"):
        work = df.loc[br_series == (1 if scope == "mech" else 0)]

    if use_cc2:
        active_df = work.loc[a.loc[work.index] == 1].copy()
        inactive_df = work.loc[a.loc[work.index] == 0].copy()
    else:
        active_df = work.loc[(work["outcome_label"] >= 1) & (work["outcome_label"] <= 3)].copy()
        inactive_df = work.loc[work["outcome_label"] == 0].copy()

    if active_df.empty:
        logging.warning("mc_balanced_pool_then_split_smiles: no active rows for balancing.")
        empty = df.iloc[0:0].copy()
        return empty, empty, empty

    balanced = _sample_inactive_for_actives(
        active_df,
        inactive_df,
        seed=int(seed),
        inactive_ratio=inactive_ratio,
        active_sample_frac=active_sample_frac,
        label="global",
    )
    return _split_balanced_pool_by_smiles(
        balanced,
        seed,
        train_frac=train_frac,
        val_frac=val_frac,
        log_prefix="pool→split(global)",
    )

# Teacher embedding is from cache (built once on 100% data). No trainable teacher module.


def phase1_cosine_loss(student_emb, teacher_emb):
    """Phase 1: cosine (direction) loss. Normalized embeddings."""
    student_norm = F.normalize(student_emb, dim=-1)
    teacher_norm = F.normalize(teacher_emb, dim=-1)
    return (1 - F.cosine_similarity(student_norm, teacher_norm, dim=-1)).mean()


def phase1_mse_loss(student_emb, teacher_emb):
    """Phase 1: MSE (magnitude) loss."""
    return F.mse_loss(student_emb, teacher_emb)


def _pool_teacher_dr_tokens(dr_tokens: torch.Tensor, dr_valid_mask: Optional[torch.Tensor] = None):
    x = dr_tokens.float()
    if dr_valid_mask is None:
        pooled = x.mean(dim=1)
        valid = torch.ones(x.size(0), device=x.device, dtype=torch.bool)
        return pooled, valid
    m = dr_valid_mask.to(device=x.device, dtype=x.dtype)
    while m.ndim < x.ndim:
        m = m.unsqueeze(-1)
    denom = m.sum(dim=1)
    valid = denom.squeeze(-1) > 0
    pooled = (x * m).sum(dim=1) / denom.clamp_min(1e-9)
    return pooled, valid


def dr_token_distill_loss(
    student_tokens: torch.Tensor,
    teacher_tokens: torch.Tensor,
    dr_valid_mask: Optional[torch.Tensor] = None,
):
    s = F.normalize(student_tokens.float(), dim=-1)
    t = F.normalize(teacher_tokens.float(), dim=-1)
    per_token = 1.0 - F.cosine_similarity(s, t, dim=-1)
    if dr_valid_mask is not None:
        m = dr_valid_mask.to(per_token.device).float()
        return (per_token * m).sum() / m.sum().clamp_min(1.0)
    return per_token.mean()


def curve_pool_distill_loss(student_curve: torch.Tensor, teacher_curve: torch.Tensor):
    h_s = F.normalize(student_curve.float(), dim=-1)
    h_t = F.normalize(teacher_curve.float(), dim=-1)
    return 1.0 - F.cosine_similarity(h_s, h_t, dim=-1).mean()


def distillation_loss(student_emb, teacher_emb, alpha=1.0):
    """Phase 1: direction (cosine) + magnitude (MSE). Normalize for stability."""
    loss_cosine = phase1_cosine_loss(student_emb, teacher_emb)
    loss_mse = phase1_mse_loss(student_emb, teacher_emb)
    return loss_cosine + alpha * loss_mse


def mech_ag_ant_f1_from_label_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean per-class F1 for mech3 agonist (0) and/or antagonist (1); inactive excluded.

    Classes with zero true support are omitted (agonist-only / antagonist-only protocols).
    """
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if y_true.size == 0:
        return float("nan")
    _, _, f1_m, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )
    scores = []
    if len(support) > 0 and int(support[0]) > 0:
        scores.append(float(f1_m[0]))
    if len(support) > 1 and int(support[1]) > 0:
        scores.append(float(f1_m[1]))
    if not scores:
        return float("nan")
    return float(np.mean(scores))


@torch.no_grad()
def eval_teacher_module_mech_ag_ant_f1(
    teacher_module: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    h_chem_cache: dict,
) -> float:
    """Val mean(agonist F1, antagonist F1) on mechanism rows for a trainable branch teacher."""
    if teacher_module is None or not hasattr(teacher_module, "mechanism_head"):
        return float("nan")
    if h_chem_cache is None:
        return float("nan")
    teacher_module.eval()
    yt_list: List[np.ndarray] = []
    yp_list: List[np.ndarray] = []
    for batch in val_loader:
        if "dr_tokens" not in batch or "branch_is_mech" not in batch:
            continue
        smiles = batch["smiles"]
        dr_tokens = batch["dr_tokens"].to(device, non_blocking=True)
        dr_valid_mask = batch.get("dr_valid_mask")
        if dr_valid_mask is not None:
            dr_valid_mask = dr_valid_mask.to(device, non_blocking=True)
        branch_is_mech = batch["branch_is_mech"].to(device, non_blocking=True)
        mech3_label = batch["mech3_label"].to(device, non_blocking=True)
        C_tokens, c_padding_mask, _ = get_batch_embeddings_from_cache(h_chem_cache, smiles, device)
        bsz = len(smiles)
        if dr_tokens.ndim == 2:
            dr_d = int(dr_tokens.size(-1))
            dr_tokens = dr_tokens.view(bsz, 15, dr_d)
        out = teacher_module(
            C_tokens, dr_tokens, dr_valid_mask=dr_valid_mask, c_padding_mask=c_padding_mask
        )
        if not isinstance(out, tuple):
            continue
        mech_logits = out[0]
        mask_mech = (branch_is_mech == 1) & (mech3_label >= 0)
        if mask_mech.any():
            yt_list.append(mech3_label[mask_mech].detach().cpu().numpy())
            yp_list.append(mech_logits[mask_mech].argmax(dim=1).detach().cpu().numpy())
    if not yt_list:
        return float("nan")
    return mech_ag_ant_f1_from_label_arrays(np.concatenate(yt_list), np.concatenate(yp_list))


def get_teacher_embedding(
    batch,
    teacher_module,
    teacher_ema,
    model_module,
    device,
    use_cache,
    h_chem_cache,
    use_ema=False,
    teacher_type=None,
    teacher_embedding_cache=None,
    *,
    phase1_co_adapt: bool = False,
):
    """
    Return teacher embedding for the batch. Default: prebuilt cache (bi/mean/fusion/cls).
    When ``phase1_co_adapt`` and ``teacher_module`` is a live CLS teacher
    (:class:`ClsConcatTeacher`, :class:`ClsScalarMixTeacher`, or :class:`ClsFiLMTeacher`),
    live forward is used.
    Returns: (teacher_embedding, te_act, te_mech, te_ac50, te_act_ema, te_mech_ema, te_ac50_ema, h_chem_reuse, teacher_emb_trainable).
    """
    if phase1_co_adapt and _is_live_cls_teacher(teacher_module):
        z = get_live_cls_concat_teacher_embedding(batch, teacher_module, device, h_chem_cache)
        return z, None, None, None, None, None, None, None, teacher_module

    smiles = batch["smiles"]
    cls_teacher = batch["cls_teacher"].to(device, non_blocking=True)
    h_chem_reuse = None

    # Use prebuilt cache when available (all teacher types).
    if teacher_embedding_cache is not None and teacher_type != "none":
        protocol_names = batch["protocol_names"]
        embs = []
        for s, p in zip(smiles, protocol_names):
            key = (str(s).strip(), p)
            if key in teacher_embedding_cache:
                embs.append(teacher_embedding_cache[key].to(device, non_blocking=True))
            else:
                embs = None
                break
        if embs is not None:
            teacher_embedding = torch.stack(embs, dim=0)
            return teacher_embedding, None, None, None, None, None, None, None, None

    # Fallback: mean — concat(mean(C), mean(D)) on the fly if cache missing.
    # Fallback: bi — same :class:`BidirectionalCrossAttnTeacher` weights as cache (shared module) if h_chem_cache + use_cache.
    if teacher_type == "bi" and "dr_tokens" in batch and h_chem_cache is not None and use_cache:
        dr_tokens = batch["dr_tokens"].to(device, non_blocking=True)
        dr_valid_mask = batch.get("dr_valid_mask")
        if dr_valid_mask is not None:
            dr_valid_mask = dr_valid_mask.to(device, non_blocking=True)
        C_tokens, c_padding_mask, h_chem_reuse = get_batch_embeddings_from_cache(h_chem_cache, smiles, device)
        chem_d = int(C_tokens.size(-1))
        dr_d = int(dr_tokens.size(-1))
        cls_dim = int(cls_teacher.shape[-1])
        bi_t = _shared_bidirectional_crossattn_teacher(chem_d, dr_d, cls_dim, device)
        with torch.no_grad():
            teacher_embedding = bi_t(
                C_tokens, dr_tokens, dr_valid_mask=dr_valid_mask, c_padding_mask=c_padding_mask
            )
        if isinstance(teacher_embedding, tuple):
            teacher_embedding = teacher_embedding[0]
        return teacher_embedding, None, None, None, None, None, None, h_chem_reuse, None

    if teacher_type == "mean" and "dr_tokens" in batch:
        dr_tokens = batch["dr_tokens"].to(device, non_blocking=True)
        dr_valid_mask = batch.get("dr_valid_mask")
        if dr_valid_mask is not None:
            dr_valid_mask = dr_valid_mask.to(device, non_blocking=True)
        if use_cache:
            C_tokens, c_padding_mask, h_chem_reuse = get_batch_embeddings_from_cache(h_chem_cache, smiles, device)
            # c_padding_mask: True = padded. Mean over valid positions.
            valid = (~c_padding_mask).unsqueeze(-1).float()
            mean_c = (C_tokens * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1e-9)
        else:
            tokens = model_module.tokenizer(smiles, padding=True, truncation=True, max_length=512, return_tensors="pt", return_attention_mask=True).to(device)
            chem_out = model_module.chemberta(**tokens)
            C_tokens = chem_out.last_hidden_state
            attn = tokens["attention_mask"]
            mean_c = (C_tokens * attn.unsqueeze(-1).float()).sum(dim=1) / torch.clamp(attn.sum(dim=1, keepdim=True).float(), min=1e-9)
            h_chem_reuse = mean_c
        chem_dim = mean_c.shape[-1]
        dr_dim = dr_tokens.shape[-1]
        if dr_valid_mask is not None:
            m = dr_valid_mask.unsqueeze(-1).float()
            # Keep denominator rank at [B, 1] so mean_d stays [B, D].
            mean_d = (dr_tokens * m).sum(dim=1) / torch.clamp(m.sum(dim=1), min=1e-9)
        else:
            mean_d = dr_tokens.mean(dim=1)
        if dr_dim != chem_dim:
            if dr_dim >= chem_dim:
                mean_d = mean_d[:, :chem_dim]
            else:
                mean_d = F.pad(mean_d, (0, chem_dim - dr_dim))
        # concat(mean(C), mean(D)); then to cls_dim: take half from each or slice/pad.
        cls_dim = cls_teacher.shape[-1]
        raw = torch.cat([mean_c, mean_d], dim=-1)
        if raw.shape[-1] >= cls_dim:
            half = cls_dim // 2
            teacher_embedding = torch.cat([mean_c[:, :half], mean_d[:, :cls_dim - half]], dim=-1)
        else:
            teacher_embedding = F.pad(raw, (0, cls_dim - raw.shape[-1]))
        return teacher_embedding, None, None, None, None, None, None, h_chem_reuse, None

    # cls teacher fallback: fixed Linear(concat(chem_mean, assay_cls) → cls_dim) when cache missing
    use_cls_concat = hasattr(model_module, "cls_teacher_projection") and model_module.cls_teacher_projection is not None
    if use_cls_concat:
        if use_cache:
            _, _, h_chem_reuse = get_batch_embeddings_from_cache(h_chem_cache, smiles, device)
        else:
            tokens = model_module.tokenizer(
                smiles, padding=True, truncation=True, max_length=512,
                return_tensors="pt", return_attention_mask=True,
            ).to(device)
            chem_out = model_module.chemberta(**tokens)
            attn = tokens["attention_mask"]
            mask_exp = attn.unsqueeze(-1).expand(chem_out.last_hidden_state.size()).float()
            h_chem_reuse = (chem_out.last_hidden_state * mask_exp).sum(dim=1) / torch.clamp(attn.sum(dim=1, keepdim=True).float(), min=1e-9)
        with torch.no_grad():
            teacher_embedding = model_module.cls_teacher_projection(
                torch.cat([h_chem_reuse, cls_teacher], dim=-1)
            )
    else:
        teacher_embedding = cls_teacher
    return teacher_embedding, None, None, None, None, None, None, h_chem_reuse, None


def _phase1_student_structure_mode(model) -> Optional[str]:
    """``BranchMeanPoolStudent`` / ``_DistillForwardWrapper`` expose ``structure_mode``; legacy students do not."""
    m = model.module if hasattr(model, "module") else model
    sm = getattr(m, "structure_mode", None)
    if isinstance(sm, str) and sm.strip():
        return sm.strip().lower()
    inner = getattr(m, "student", None)
    if inner is not None:
        sm2 = getattr(inner, "structure_mode", None)
        if isinstance(sm2, str) and sm2.strip():
            return sm2.strip().lower()
    return None


def _phase1_student_forward_kwargs(
    batch: dict, device, *, include_text: bool = True
) -> Dict[str, torch.Tensor]:
    """Optional toxprint / SMILES tokens / protocol text tensors for Phase 1 student forward."""
    kw: Dict[str, torch.Tensor] = {}
    tox_vec = batch.get("toxprint")
    if tox_vec is not None:
        kw["toxprint_vec"] = tox_vec.to(device, non_blocking=True)
    morg_vec = batch.get("morgan")
    if morg_vec is not None:
        kw["morgan_vec"] = morg_vec.to(device, non_blocking=True)
    tid = batch.get("input_ids")
    am = batch.get("attention_mask")
    if tid is not None and am is not None:
        kw["input_ids"] = tid.to(device, non_blocking=True)
        kw["attention_mask"] = am.to(device, non_blocking=True)
    if include_text:
        text_tokens = batch.get("text_tokens")
        if text_tokens is not None:
            kw["text_tokens"] = text_tokens.to(device, non_blocking=True)
            text_valid_mask = batch.get("text_valid_mask")
            if text_valid_mask is not None:
                kw["text_valid_mask"] = text_valid_mask.to(device, non_blocking=True)
    return kw


def _phase1_student_forward_kwargs_for_model(model, batch: dict, device) -> Dict[str, torch.Tensor]:
    """Phase-1 forward kwargs; protocol text only for ``chem_text`` students."""
    include_text = _phase1_student_structure_mode(model) == "chem_text"
    return _phase1_student_forward_kwargs(batch, device, include_text=include_text)


def train_student_distillation_mc(train_ds, val_loader, model, cfg,
                                   protocol_to_idx, teacher_cls_df, mc_iteration,
                                   teacher_module=None, teacher_ema=None, h_chem_cache=None,
                                   train_num_workers=None, phase1_collate_fn=None,
                                   mechanism_w=None, nonmech_w=None):
    """Phase 1: Distillation (student ``z`` toward teacher ``z``).

    Default: frozen teacher embedding cache per (smiles, protocol).
    Co-adapt (``phase1_co_adapt_enabled`` + :class:`ClsConcatTeacher``): optional legacy path — cosine+MSE
    distill with optional teacher branch CE. Freeze teacher when val F1 ≤ ``PHASE1_TEACHER_MECH_AG_ANT_F1_MIN``.

    **ToxPrint / tokens:** batches may include ``"toxprint"`` (stacked vectors) and optional ``input_ids`` /
    ``attention_mask``. These are forwarded as ``toxprint_vec`` / token tensors to ``model(...)``. If the student
    uses ``structure_mode`` in ``("toxprint", "both")`` but batches omit ``"toxprint"``, distillation runs with
    implicit zero descriptors (logged once per run). Prefer passing ``phase1_collate_fn=collate_branch`` from the
    branch runner so collation matches Phase 2 (including optional ``BRANCH_COLLATE_TOKENIZE_SMILES``).

    train_num_workers: if set, overrides cfg.NUM_WORKERS for the train DataLoader (branch runner caps FD use).
    phase1_collate_fn: optional collate callable; default is this module's ``collate_fn``.
    """
    import gc
    import torch.distributed as dist
    if dist.is_initialized():
        rank = dist.get_rank()
    else:
        rank = 0

    nw = int(cfg.NUM_WORKERS) if train_num_workers is None else max(0, int(train_num_workers))
    nw = _max_safe_dataloader_workers(nw, rank, label="Phase 1 distillation train DataLoader")
    pin_mem = bool(getattr(cfg, "PIN_MEMORY", False))
    # On some Linux clusters, pin_memory + multiprocessing DataLoader workers can crash with
    # "received 0 items of ancdata" / "Pin memory thread exited unexpectedly".
    # Keep pinning for single-process loading, but disable it when worker processes are used.
    if nw > 0 and pin_mem:
        if rank == 0:
            logging.warning(
                "Disabling DataLoader pin_memory for Phase 1 (num_workers=%d) to avoid ancdata/pin-memory-thread IPC crashes.",
                nw,
            )
        pin_mem = False
    dl_common = {"pin_memory": pin_mem}
    if nw > 0:
        dl_common["num_workers"] = nw
        dl_common["persistent_workers"] = cfg.PERSISTENT_WORKERS
        dl_common["prefetch_factor"] = cfg.PREFETCH_FACTOR
    else:
        dl_common["num_workers"] = 0

    dl_seed = int(getattr(cfg, "SEED", 42)) + int(mc_iteration)
    is_ddp = bool(getattr(cfg, "DDP", False))
    repro_kw = make_train_dataloader_repro_kwargs(dl_seed, nw, include_generator=not is_ddp)

    _collate = collate_fn if phase1_collate_fn is None else phase1_collate_fn

    train_sampler = None
    if is_ddp:
        train_sampler = DistributedSampler(train_ds, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=True)
        train_loader = DataLoader(
            train_ds, batch_size=cfg.BATCH_SIZE, shuffle=False, sampler=train_sampler, collate_fn=_collate,
            **dl_common,
            **repro_kw,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True, collate_fn=_collate,
            **dl_common,
            **repro_kw,
        )

    model_module = model.module if hasattr(model, "module") else model
    student_module = getattr(model, "student", model_module)
    device = cfg.DEVICE
    phase1_full_co_adapt = bool(
        phase1_co_adapt_enabled(cfg)
        and teacher_module is not None
        and isinstance(teacher_module, ClsConcatTeacher)
    )
    phase1_scalar_mix = bool(
        teacher_module is not None and isinstance(teacher_module, ClsScalarMixTeacher)
    )
    phase1_cls_film = bool(
        teacher_module is not None and isinstance(teacher_module, ClsFiLMTeacher)
    )
    # Live CLS teacher path (FiLM / scalar mix / full concat co-adapt): detach target, optional teacher CE.
    phase1_co_adapt = phase1_full_co_adapt or phase1_scalar_mix or phase1_cls_film
    phase1_primary_teacher = str(getattr(cfg, "TEACHER_TYPE", "bi")).strip().lower() != "none"
    use_cache = h_chem_cache is not None and getattr(student_module, "freeze_chemberta", False)
    use_shuffle_dr = getattr(cfg, "USE_SHUFFLE_DR_PROTOCOL", False)
    phase1_loss_type = getattr(cfg, "PHASE1_DISTILL_LOSS", "cosine_plus_mse")
    phase1_mse_alpha = getattr(cfg, "PHASE1_DISTILL_MSE_ALPHA", 1.0)
    use_curve_distill = bool(getattr(cfg, "BRANCH_CURVE_DISTILL", False))
    lambda_curve_pool = (
        float(getattr(cfg, "BRANCH_CURVE_POOL_DISTILL_WEIGHT", 0.0)) if use_curve_distill else 0.0
    )
    lambda_curve_tok = (
        float(getattr(cfg, "BRANCH_CURVE_TOK_DISTILL_WEIGHT", 0.0)) if use_curve_distill else 0.0
    )
    log_separate_losses = (phase1_loss_type == "cosine_plus_mse")
    if rank == 0:
        logging.info(
            "    [Phase1] curve distill: enabled=%s lambda_pool=%.4f lambda_tok=%.4f",
            use_curve_distill,
            lambda_curve_pool,
            lambda_curve_tok,
        )

    # Phase 1 Chem×protocol-text teacher: offline ChemBERTa×BioLinkBERT fusion embeddings per
    # (SMILES, protocol) from ``text_teacher_protocol_cache.py``. Student distills z_student against
    # this target in parallel with the primary teacher (same Phase 1 cosine[+MSE] form). Skipped
    # if the cache is missing or any batch pair is uncached (full-batch fallback, matching the
    # legacy ``get_teacher_embedding`` semantics).
    text_teacher_cache = getattr(cfg, "TEXT_TEACHER_EMBEDDING_CACHE", None)
    use_text_teacher = (
        bool(
            getattr(
                cfg,
                "PHASE1_CHEM_BIOLINK_TEACHER",
                getattr(
                    cfg,
                    "PHASE1_CHEM_PROTOCOL_TEACHER",
                    getattr(cfg, "BRANCH_USE_TEXT_TEACHER", False),
                ),
            )
        )
        and text_teacher_cache is not None
        and len(text_teacher_cache) > 0
    )
    lambda_text = float(getattr(cfg, "BRANCH_TEXT_TEACHER_WEIGHT", 0.0)) if use_text_teacher else 0.0
    _phase1_sm = _phase1_student_structure_mode(model)
    if _phase1_sm == "chem_text":
        # Student already fuses protocol text; curve pseudo-DR is unused. Main teacher = CLS / bi-DR only.
        use_curve_distill = False
        lambda_curve_pool = 0.0
        lambda_curve_tok = 0.0
        use_text_teacher = False
        lambda_text = 0.0
    if rank == 0:
        logging.info(
            "    [Phase1] chem×BioLinkBERT teacher (offline cache): enabled=%s lambda=%.4f cache_size=%s",
            use_text_teacher and lambda_text > 0.0,
            lambda_text,
            (len(text_teacher_cache) if text_teacher_cache is not None else 0),
        )
        if _phase1_sm == "chem_text":
            logging.info(
                "    [Phase1] chem_text: distill fused z toward TEACHER_TYPE=%s only (deploy path = Chem×text).",
                getattr(cfg, "TEACHER_TYPE", "bi"),
            )
        if not phase1_primary_teacher and use_text_teacher and lambda_text > 0.0:
            logging.info(
                "    [Phase1] primary teacher off (TEACHER_TYPE=none); z-distill uses chem×BioLinkBERT cache only."
            )

    _phase1_teacher_f1_floor_raw = getattr(cfg, "PHASE1_TEACHER_MECH_AG_ANT_F1_MIN", None)
    _phase1_teacher_f1_floor: Optional[float] = None
    if _phase1_teacher_f1_floor_raw is not None:
        _phase1_teacher_f1_floor = float(_phase1_teacher_f1_floor_raw)
    teacher_frozen = False
    teacher_mech_ag_ant_f1_peak = float("-inf")
    _phase1_freeze_min_epochs = int(getattr(cfg, "PHASE1_TEACHER_FREEZE_MIN_EPOCHS", 5))
    _phase1_fixed_teacher_epochs = max(0, int(getattr(cfg, "PHASE1_FIXED_TEACHER_EPOCHS", 0)))
    teacher_embedding_cache = getattr(cfg, "TEACHER_EMBEDDING_CACHE", None)
    if phase1_co_adapt:
        teacher_embedding_cache = None
    if rank == 0 and phase1_cls_film:
        logging.info(
            "    [Phase1] CLS FiLM teacher: z=proj(FiLM(chem; assay_CLS)), "
            "assay CLS modulates ChemBERTa (static cache off)."
        )
        if bool(getattr(cfg, "PHASE1_TEACHER_BRANCH_CE", True)):
            logging.info(
                "    [Phase1] FiLM teacher branch CE: enabled (trains FiLM + proj + heads)."
            )
    if rank == 0 and phase1_scalar_mix:
        logging.info(
            "    [Phase1] CLS scalar-mix teacher: z=w·chem+(1-w)·assay_CLS, "
            "learnable w=σ(α) via teacher branch CE (static cache off)."
        )
        if bool(getattr(cfg, "PHASE1_TEACHER_BRANCH_CE", True)):
            logging.info(
                "    [Phase1] scalar-mix teacher branch CE: enabled (trains α and small heads)."
            )
    if rank == 0 and phase1_full_co_adapt:
        logging.info(
            "    [Phase1] co-adaptive CLS-concat teacher (live z_teacher; static TEACHER_EMBEDDING_CACHE disabled)."
        )
        use_teacher_branch_ce = bool(getattr(cfg, "PHASE1_TEACHER_BRANCH_CE", True))
        if use_teacher_branch_ce:
            logging.info(
                "    [Phase1] co-adapt teacher branch CE: enabled (mech/non-mech heads on teacher z)."
            )
        if _phase1_fixed_teacher_epochs > 0:
            logging.info(
                "    [Phase1] epochs 1–%d: fixed teacher (student-only distill); co-adapt from epoch %d.",
                _phase1_fixed_teacher_epochs,
                _phase1_fixed_teacher_epochs + 1,
            )
        if _phase1_teacher_f1_floor is not None:
            logging.info(
                "    [Phase1] freeze teacher when epoch≥%d AND val mech ag+ant F1≤%.4f "
                "(after peak F1 was above floor); else co-adapt all Phase 1.",
                _phase1_freeze_min_epochs,
                _phase1_teacher_f1_floor,
            )
        else:
            logging.info(
                "    [Phase1] no PHASE1_TEACHER_MECH_AG_ANT_F1_MIN floor — teacher co-adapt for all Phase 1 epochs."
            )
    def _build_phase1_optimizer(*, include_teacher: bool):
        p = _phase1_distill_trainable_params(
            model,
            teacher_module if phase1_co_adapt else None,
            teacher_frozen=not include_teacher,
        )
        return torch.optim.AdamW(p, lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY), p

    _phase1_optimizer_includes_teacher = bool(
        phase1_co_adapt
        and teacher_module is not None
        and not teacher_frozen
        and _phase1_fixed_teacher_epochs == 0
    )
    optimizer, params = _build_phase1_optimizer(include_teacher=_phase1_optimizer_includes_teacher)
    scaler = get_scaler() if cfg.USE_AMP else None
    best_val_loss = float("inf")
    patience_counter = 0
    _phase1_toxprint_guard_done = False

    for epoch in range(cfg.MAX_EPOCHS_DISTILL):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        _past_fixed_teacher = (epoch + 1) > _phase1_fixed_teacher_epochs
        _include_teacher_in_opt = bool(
            phase1_co_adapt
            and teacher_module is not None
            and not teacher_frozen
            and _past_fixed_teacher
        )
        if _include_teacher_in_opt != _phase1_optimizer_includes_teacher:
            _phase1_optimizer_includes_teacher = _include_teacher_in_opt
            optimizer, params = _build_phase1_optimizer(include_teacher=_include_teacher_in_opt)
            if rank == 0 and _include_teacher_in_opt:
                logging.info(
                    "    [Phase1] epoch %d: co-adapt teacher added to optimizer.",
                    epoch + 1,
                )
        model.train()
        _phase1_teacher_updates = _include_teacher_in_opt
        if _phase1_teacher_updates:
            teacher_module.train()
        elif phase1_co_adapt and teacher_module is not None:
            teacher_module.eval()
        train_losses = []
        train_cosine_losses = [] if log_separate_losses else None
        train_mse_losses = [] if log_separate_losses else None
        train_curve_pool_losses = [] if (use_curve_distill and lambda_curve_pool > 0.0) else None
        train_curve_tok_losses = [] if (use_curve_distill and lambda_curve_tok > 0.0) else None
        train_text_losses = [] if (use_text_teacher and lambda_text > 0.0) else None
        train_teacher_ce_losses = [] if phase1_co_adapt else None
        _phase1_teacher_ce_w = float(getattr(cfg, "PHASE1_TEACHER_BRANCH_CE_WEIGHT", 1.0))
        for batch in train_loader:
            if use_shuffle_dr:
                shuffle_dr_and_protocol_in_batch(batch)
            smiles = batch['smiles']
            protocol_idx = batch['protocol_indices'].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            cache_this = h_chem_cache if use_cache else None
            autocast_ctx = get_autocast() if cfg.USE_AMP else get_autocast_disabled()
            with autocast_ctx:
                if not _phase1_toxprint_guard_done:
                    _phase1_toxprint_guard_done = True
                    sm1 = _phase1_student_structure_mode(model)
                    if sm1 in ("toxprint", "both") and "toxprint" not in batch and rank == 0:
                        logging.warning(
                            "Phase 1 distillation: student structure_mode=%r but batches have no 'toxprint' key — "
                            "ToxPrint is all zeros; use BranchProtocolDataset + collate_branch (and "
                            "BRANCH_STRUCTURE_MODE toxprint|both with BRANCH_TOXPRINT_FEATURES_PATH), or pass "
                            "phase1_collate_fn=collate_branch.",
                            sm1,
                        )
                    if sm1 == "chem_text" and "text_tokens" not in batch and rank == 0:
                        logging.warning(
                            "Phase 1 distillation: student structure_mode='chem_text' but batches have no "
                            "'text_tokens' key — use BranchProtocolDataset with protocol_text_lookup and "
                            "collate_branch (build tokens via text_teacher_protocol_cache.py).",
                        )
                # Teacher target is (SMILES, protocol) only; omit assay metadata so MSE/cosine align.
                fwd_kw = _phase1_student_forward_kwargs_for_model(model, batch, device)
                model_out = model(
                    smiles,
                    protocol_idx,
                    h_chem_cache=cache_this,
                    assay_meta_idxs=None,
                    **fwd_kw,
                )
                if isinstance(model_out, tuple):
                    z_student = model_out[2]
                    pseudo_dr_tokens = model_out[3] if len(model_out) > 3 else None
                    curve_latent = model_out[4] if len(model_out) > 4 else None
                else:
                    raise RuntimeError("Phase 1 distillation expected tuple output from student model.")
                loss = torch.tensor(0.0, device=device)
                if phase1_primary_teacher:
                    teacher_embedding, *_ = get_teacher_embedding(
                        batch,
                        teacher_module,
                        teacher_ema,
                        model_module,
                        device,
                        use_cache,
                        h_chem_cache,
                        use_ema=False,
                        teacher_type=getattr(cfg, "TEACHER_TYPE", "bi"),
                        teacher_embedding_cache=teacher_embedding_cache,
                        phase1_co_adapt=phase1_co_adapt,
                    )
                    loss_dist, loss_cos, loss_mse = _phase1_distill_loss(
                        z_student,
                        teacher_embedding.detach() if phase1_co_adapt else teacher_embedding,
                        phase1_loss_type=phase1_loss_type,
                        phase1_mse_alpha=phase1_mse_alpha,
                    )
                    loss = loss + loss_dist
                    if log_separate_losses and loss_cos is not None:
                        train_cosine_losses.append(loss_cos.item())
                        if loss_mse is not None:
                            train_mse_losses.append(loss_mse.item())
                if (
                    _phase1_teacher_updates
                    and _is_live_cls_teacher(teacher_module)
                    and bool(getattr(cfg, "PHASE1_TEACHER_BRANCH_CE", True))
                    and mechanism_w is not None
                    and nonmech_w is not None
                    and h_chem_cache is not None
                ):
                    loss_teacher_ce = _phase1_teacher_branch_ce_loss(
                        teacher_module,
                        batch,
                        h_chem_cache,
                        device,
                        mechanism_w.to(device),
                        nonmech_w.to(device),
                        loss_scope=str(getattr(cfg, "BRANCH_TRAIN_LOSS_BRANCHES", "both") or "both"),
                    )
                    loss = loss + _phase1_teacher_ce_w * loss_teacher_ce
                    if train_teacher_ce_losses is not None:
                        train_teacher_ce_losses.append(loss_teacher_ce.item())
                if lambda_text > 0.0:
                    text_teacher_embedding = get_text_teacher_embedding(
                        batch, device, text_teacher_cache
                    )
                    if text_teacher_embedding is not None:
                        if phase1_loss_type == "cosine_plus_mse":
                            loss_text_cos = phase1_cosine_loss(z_student, text_teacher_embedding)
                            if phase1_mse_alpha > 0.0:
                                loss_text_mse = phase1_mse_loss(z_student, text_teacher_embedding)
                                loss_text = loss_text_cos + phase1_mse_alpha * loss_text_mse
                            else:
                                loss_text = loss_text_cos
                        else:
                            loss_text = phase1_mse_loss(z_student, text_teacher_embedding)
                        loss = loss + lambda_text * loss_text
                        if train_text_losses is not None:
                            train_text_losses.append(loss_text.item())
                if (
                    use_curve_distill
                    and (lambda_curve_pool > 0.0 or lambda_curve_tok > 0.0)
                    and "dr_tokens" in batch
                ):
                    teacher_tokens = batch["dr_tokens"].to(device)
                    dr_valid_mask = (
                        batch.get("dr_valid_mask").to(device)
                        if batch.get("dr_valid_mask") is not None
                        else None
                    )
                    if lambda_curve_tok > 0.0 and pseudo_dr_tokens is not None:
                        loss_curve_tok = dr_token_distill_loss(pseudo_dr_tokens, teacher_tokens, dr_valid_mask)
                        loss = loss + lambda_curve_tok * loss_curve_tok
                        if train_curve_tok_losses is not None:
                            train_curve_tok_losses.append(loss_curve_tok.item())
                    if lambda_curve_pool > 0.0 and curve_latent is not None:
                        teacher_curve, valid_curve = _pool_teacher_dr_tokens(teacher_tokens, dr_valid_mask)
                        if valid_curve.any():
                            loss_curve_pool = curve_pool_distill_loss(
                                curve_latent[valid_curve], teacher_curve[valid_curve]
                            )
                            loss = loss + lambda_curve_pool * loss_curve_pool
                            if train_curve_pool_losses is not None:
                                train_curve_pool_losses.append(loss_curve_pool.item())

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
            train_losses.append(loss.item())

        avg_train_loss = np.mean(train_losses)
        if val_loader is not None:
            model.eval()
            val_losses = []
            val_cosine_losses = [] if log_separate_losses else None
            val_mse_losses = [] if log_separate_losses else None
            val_curve_pool_losses = [] if (use_curve_distill and lambda_curve_pool > 0.0) else None
            val_curve_tok_losses = [] if (use_curve_distill and lambda_curve_tok > 0.0) else None
            val_text_losses = [] if (use_text_teacher and lambda_text > 0.0) else None
            with torch.no_grad():
                for batch in val_loader:
                    if use_shuffle_dr:
                        shuffle_dr_and_protocol_in_batch(batch)
                    smiles = batch['smiles']
                    protocol_idx = batch['protocol_indices'].to(device)
                    cache_this = h_chem_cache if use_cache else None
                    with get_autocast_disabled():
                        fwd_kw = _phase1_student_forward_kwargs_for_model(model, batch, device)
                        model_out = model(
                            smiles,
                            protocol_idx,
                            h_chem_cache=cache_this,
                            assay_meta_idxs=None,
                            **fwd_kw,
                        )
                        if isinstance(model_out, tuple):
                            z_student = model_out[2]
                            pseudo_dr_tokens = model_out[3] if len(model_out) > 3 else None
                            curve_latent = model_out[4] if len(model_out) > 4 else None
                        else:
                            raise RuntimeError("Phase 1 distillation expected tuple output from student model.")
                        loss = torch.tensor(0.0, device=device)
                        if phase1_primary_teacher:
                            teacher_embedding, *_ = get_teacher_embedding(
                                batch,
                                teacher_module,
                                teacher_ema,
                                model_module,
                                device,
                                use_cache,
                                h_chem_cache,
                                use_ema=False,
                                teacher_type=getattr(cfg, "TEACHER_TYPE", "bi"),
                                teacher_embedding_cache=teacher_embedding_cache,
                                phase1_co_adapt=phase1_co_adapt,
                            )
                            loss_dist, loss_cos, loss_mse = _phase1_distill_loss(
                                z_student,
                                teacher_embedding.detach() if phase1_co_adapt else teacher_embedding,
                                phase1_loss_type=phase1_loss_type,
                                phase1_mse_alpha=phase1_mse_alpha,
                            )
                            loss = loss + loss_dist
                            if log_separate_losses and loss_cos is not None:
                                val_cosine_losses.append(loss_cos.item())
                                if loss_mse is not None:
                                    val_mse_losses.append(loss_mse.item())
                        if lambda_text > 0.0:
                            text_teacher_embedding = get_text_teacher_embedding(
                                batch, device, text_teacher_cache
                            )
                            if text_teacher_embedding is not None:
                                if phase1_loss_type == "cosine_plus_mse":
                                    loss_text_cos = phase1_cosine_loss(z_student, text_teacher_embedding)
                                    if phase1_mse_alpha > 0.0:
                                        loss_text_mse = phase1_mse_loss(z_student, text_teacher_embedding)
                                        loss_text = loss_text_cos + phase1_mse_alpha * loss_text_mse
                                    else:
                                        loss_text = loss_text_cos
                                else:
                                    loss_text = phase1_mse_loss(z_student, text_teacher_embedding)
                                loss = loss + lambda_text * loss_text
                                if val_text_losses is not None:
                                    val_text_losses.append(loss_text.item())
                        if (
                            use_curve_distill
                            and (lambda_curve_pool > 0.0 or lambda_curve_tok > 0.0)
                            and "dr_tokens" in batch
                        ):
                            teacher_tokens = batch["dr_tokens"].to(device)
                            dr_valid_mask = (
                                batch.get("dr_valid_mask").to(device)
                                if batch.get("dr_valid_mask") is not None
                                else None
                            )
                            if lambda_curve_tok > 0.0 and pseudo_dr_tokens is not None:
                                loss_curve_tok = dr_token_distill_loss(pseudo_dr_tokens, teacher_tokens, dr_valid_mask)
                                loss = loss + lambda_curve_tok * loss_curve_tok
                                if val_curve_tok_losses is not None:
                                    val_curve_tok_losses.append(loss_curve_tok.item())
                            if lambda_curve_pool > 0.0 and curve_latent is not None:
                                teacher_curve, valid_curve = _pool_teacher_dr_tokens(teacher_tokens, dr_valid_mask)
                                if valid_curve.any():
                                    loss_curve_pool = curve_pool_distill_loss(
                                        curve_latent[valid_curve], teacher_curve[valid_curve]
                                    )
                                    loss = loss + lambda_curve_pool * loss_curve_pool
                                    if val_curve_pool_losses is not None:
                                        val_curve_pool_losses.append(loss_curve_pool.item())
                    val_losses.append(loss.item())
            avg_val_loss = np.mean(val_losses)
            teacher_mech_ag_ant_f1 = float("nan")
            teacher_student_val_cos = float("nan")
            teacher_f1_gate_ok = True
            if phase1_co_adapt and val_loader is not None and h_chem_cache is not None:
                teacher_mech_ag_ant_f1 = eval_co_adapt_teacher_mech_ag_ant_f1(
                    teacher_module,
                    val_loader,
                    h_chem_cache,
                    device,
                )
                teacher_student_val_cos = eval_co_adapt_teacher_student_val_cos(
                    model,
                    teacher_module,
                    val_loader,
                    h_chem_cache,
                    device,
                    use_cache=use_cache,
                )
            if np.isfinite(teacher_mech_ag_ant_f1):
                teacher_mech_ag_ant_f1_peak = max(teacher_mech_ag_ant_f1_peak, teacher_mech_ag_ant_f1)
            if phase1_full_co_adapt and _phase1_teacher_f1_floor is not None:
                if teacher_frozen:
                    teacher_f1_gate_ok = True
                else:
                    _at_or_below_floor = (
                        np.isfinite(teacher_mech_ag_ant_f1)
                        and teacher_mech_ag_ant_f1 <= _phase1_teacher_f1_floor
                    )
                    _was_above_floor = teacher_mech_ag_ant_f1_peak > _phase1_teacher_f1_floor
                    teacher_f1_gate_ok = not _at_or_below_floor or not _was_above_floor
                    _epoch_ok = (epoch + 1) >= _phase1_freeze_min_epochs
                    _freeze_ready = (
                        _at_or_below_floor
                        and _was_above_floor
                        and _epoch_ok
                        and not teacher_frozen
                        and h_chem_cache is not None
                    )
                    if _freeze_ready:
                        _freeze_module_params(teacher_module)
                        teacher_frozen = True
                        _phase1_optimizer_includes_teacher = False
                        optimizer, params = _build_phase1_optimizer(include_teacher=False)
                        if rank == 0:
                            logging.info(
                                "    [Phase1] teacher frozen at epoch %d "
                                "(val mech ag+ant F1=%.4f ≤ floor %.4f, peak=%.4f, cos=%.4f); "
                                "student-only distill continues.",
                                epoch + 1,
                                teacher_mech_ag_ant_f1,
                                _phase1_teacher_f1_floor,
                                teacher_mech_ag_ant_f1_peak,
                                teacher_student_val_cos,
                            )
                    elif rank == 0 and not teacher_frozen and _phase1_teacher_updates:
                        if _at_or_below_floor and not _was_above_floor:
                            logging.info(
                                "    [Phase1] val mech ag+ant F1=%.4f ≤ floor %.4f but peak never exceeded "
                                "floor — co-adapt continues.",
                                teacher_mech_ag_ant_f1,
                                _phase1_teacher_f1_floor,
                            )
                        elif not _epoch_ok:
                            logging.info(
                                "    [Phase1] val mech ag+ant F1=%.4f (peak=%.4f) but epoch %d < min %d — "
                                "co-adapt continues.",
                                teacher_mech_ag_ant_f1,
                                teacher_mech_ag_ant_f1_peak,
                                epoch + 1,
                                _phase1_freeze_min_epochs,
                            )
                        elif _was_above_floor and not _at_or_below_floor:
                            logging.info(
                                "    [Phase1] val mech ag+ant F1=%.4f above floor %.4f (peak=%.4f) — "
                                "co-adapt continues.",
                                teacher_mech_ag_ant_f1,
                                _phase1_teacher_f1_floor,
                                teacher_mech_ag_ant_f1_peak,
                            )
            if (epoch + 1) % 2 == 0 and rank == 0:
                if log_separate_losses:
                    avg_train_cos = np.mean(train_cosine_losses)
                    avg_train_mse = np.mean(train_mse_losses)
                    avg_val_cos = np.mean(val_cosine_losses)
                    avg_val_mse = np.mean(val_mse_losses)
                    curve_extra = ""
                    if train_curve_pool_losses and val_curve_pool_losses:
                        curve_extra += (
                            f", curve_pool={np.mean(train_curve_pool_losses):.4f}; "
                            f"val_curve_pool={np.mean(val_curve_pool_losses):.4f}"
                        )
                    if train_curve_tok_losses and val_curve_tok_losses:
                        curve_extra += (
                            f", curve_tok={np.mean(train_curve_tok_losses):.4f}; "
                            f"val_curve_tok={np.mean(val_curve_tok_losses):.4f}"
                        )
                    if train_text_losses and val_text_losses:
                        curve_extra += (
                            f", text={np.mean(train_text_losses):.4f}; "
                            f"val_text={np.mean(val_text_losses):.4f}"
                        )
                    teacher_extra = ""
                    if phase1_co_adapt and np.isfinite(teacher_mech_ag_ant_f1):
                        teacher_extra = f", teacher_mech_ag_ant_f1={teacher_mech_ag_ant_f1:.4f}"
                    if phase1_co_adapt and np.isfinite(teacher_student_val_cos):
                        teacher_extra += f", val_cos_z_s_z_t={teacher_student_val_cos:.4f}"
                    if train_teacher_ce_losses:
                        teacher_extra += f", teacher_ce={np.mean(train_teacher_ce_losses):.4f}"
                    if phase1_scalar_mix and isinstance(teacher_module, ClsScalarMixTeacher):
                        teacher_extra += f", mix_w_chem={float(teacher_module.mix_weight().detach()):.4f}"
                    logging.info(
                        f"    Epoch {epoch+1}/{cfg.MAX_EPOCHS_DISTILL}: train_loss={avg_train_loss:.4f} (cos={avg_train_cos:.4f}, mse={avg_train_mse:.4f}), "
                        f"val_loss={avg_val_loss:.4f} (cos={avg_val_cos:.4f}, mse={avg_val_mse:.4f}{curve_extra}{teacher_extra})"
                    )
                else:
                    curve_extra = ""
                    if train_curve_pool_losses and val_curve_pool_losses:
                        curve_extra += (
                            f" train_curve_pool={np.mean(train_curve_pool_losses):.4f} "
                            f"val_curve_pool={np.mean(val_curve_pool_losses):.4f}"
                        )
                    if train_curve_tok_losses and val_curve_tok_losses:
                        curve_extra += (
                            f" train_curve_tok={np.mean(train_curve_tok_losses):.4f} "
                            f"val_curve_tok={np.mean(val_curve_tok_losses):.4f}"
                        )
                    if train_text_losses and val_text_losses:
                        curve_extra += (
                            f" train_text={np.mean(train_text_losses):.4f} "
                            f"val_text={np.mean(val_text_losses):.4f}"
                        )
                    teacher_extra = ""
                    if phase1_co_adapt and np.isfinite(teacher_mech_ag_ant_f1):
                        teacher_extra = f" teacher_mech_ag_ant_f1={teacher_mech_ag_ant_f1:.4f}"
                    if phase1_co_adapt and np.isfinite(teacher_student_val_cos):
                        teacher_extra += f" val_cos_z_s_z_t={teacher_student_val_cos:.4f}"
                    if train_teacher_ce_losses:
                        teacher_extra += f" teacher_ce={np.mean(train_teacher_ce_losses):.4f}"
                    if phase1_scalar_mix and isinstance(teacher_module, ClsScalarMixTeacher):
                        teacher_extra += f" mix_w_chem={float(teacher_module.mix_weight().detach()):.4f}"
                    logging.info(
                        f"    Epoch {epoch+1}/{cfg.MAX_EPOCHS_DISTILL}: train_loss={avg_train_loss:.4f}, "
                        f"val_loss={avg_val_loss:.4f}{curve_extra}{teacher_extra}"
                    )
            loss_improved = avg_val_loss < best_val_loss
            if (
                loss_improved
                and not teacher_f1_gate_ok
                and phase1_full_co_adapt
                and _phase1_teacher_f1_floor is not None
                and not teacher_frozen
            ):
                if rank == 0:
                    logging.warning(
                        "    [Phase1] val distill loss improved but teacher mech ag+ant F1=%.4f ≤ floor %.4f "
                        "(sacrifice limit); skipping best checkpoint.",
                        teacher_mech_ag_ant_f1,
                        _phase1_teacher_f1_floor,
                    )
            if loss_improved and teacher_f1_gate_ok:
                best_val_loss = avg_val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= cfg.PATIENCE:
                    break
        else:
            best_val_loss = avg_train_loss
            if (epoch + 1) % 2 == 0 and rank == 0:
                if log_separate_losses and train_cosine_losses and train_mse_losses:
                    avg_train_cos = np.mean(train_cosine_losses)
                    avg_train_mse = np.mean(train_mse_losses)
                    curve_extra = ""
                    if train_curve_pool_losses:
                        curve_extra += f", curve_pool={np.mean(train_curve_pool_losses):.4f}"
                    if train_curve_tok_losses:
                        curve_extra += f", curve_tok={np.mean(train_curve_tok_losses):.4f}"
                    if train_text_losses:
                        curve_extra += f", text={np.mean(train_text_losses):.4f}"
                    logging.info(
                        f"    Epoch {epoch+1}/{cfg.MAX_EPOCHS_DISTILL}: train_loss={avg_train_loss:.4f} (cos={avg_train_cos:.4f}, mse={avg_train_mse:.4f}{curve_extra})"
                    )
                else:
                    curve_extra = ""
                    if train_curve_pool_losses:
                        curve_extra += f" train_curve_pool={np.mean(train_curve_pool_losses):.4f}"
                    if train_curve_tok_losses:
                        curve_extra += f" train_curve_tok={np.mean(train_curve_tok_losses):.4f}"
                    if train_text_losses:
                        curve_extra += f" train_text={np.mean(train_text_losses):.4f}"
                    logging.info(f"    Epoch {epoch+1}/{cfg.MAX_EPOCHS_DISTILL}: train_loss={avg_train_loss:.4f}{curve_extra}")
    _shutdown_dataloader_workers(train_loader)
    gc.collect()
    return best_val_loss


def _mp_af_unix_tempdir_too_long_for_workers() -> Tuple[bool, int, str]:
    """Detect temp dirs so deep that ``multiprocessing`` FD sharing can fail (``OSError: AF_UNIX path too long``).

    PyTorch DataLoader workers + CUDA tensor IPC use the stdlib resource sharer, which binds a Unix socket
    under ``TMPDIR`` / ``tempfile.gettempdir()``. Typical Linux ``sun_path`` limits are ~103--107 bytes.
    """
    import tempfile

    td_tmp = os.environ.get("TMPDIR") or ""
    td_def = tempfile.gettempdir()
    worst = td_tmp if td_tmp and len(os.fsencode(td_tmp)) >= len(os.fsencode(td_def)) else td_def
    nbyte = len(os.fsencode(worst))
    # Leave headroom: listener binds a socket *under* ``worst``; Linux ``sun_path`` ~103--107 bytes total.
    return (nbyte > 72, nbyte, worst)


def _max_safe_dataloader_workers(requested: int, rank: int = 0, label: str = "DataLoader") -> int:
    """Cap ``num_workers`` so forked workers do not hit RLIMIT_NOFILE (errno 24).

    Uses RLIMIT_NOFILE and, on Linux, the current open FD count under ``/proc/self/fd``.
    """
    if requested <= 0:
        return 0
    too_long, nbyte, tdir = _mp_af_unix_tempdir_too_long_for_workers()
    if too_long:
        if rank == 0:
            logging.warning(
                "%s: temp directory path is long (%s bytes under %r); multiprocessing can fail with "
                "``OSError: AF_UNIX path too long`` when sharing tensors. Using num_workers=0. "
                "Set a short TMPDIR (e.g. ``export TMPDIR=/tmp``) to enable DataLoader workers.",
                label,
                nbyte,
                tdir,
            )
        return 0
    try:
        import resource

        soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (AttributeError, ValueError, OSError):
        return requested
    try:
        n_open = len(os.listdir("/proc/self/fd"))
    except OSError:
        n_open = int(soft) // 2
    # IPC pipes, shared state, and tokenizer/model handles per worker — conservative.
    per_worker = 20
    margin = 96
    avail = int(soft) - int(n_open) - margin
    if avail < per_worker:
        if rank == 0:
            logging.warning(
                "%s: RLIMIT_NOFILE soft=%s with ~%s fds already open leaves no room for workers; "
                "using num_workers=0 (raise ``ulimit -n`` or reduce open files elsewhere).",
                label,
                soft,
                n_open,
            )
        return 0
    cap = min(int(requested), avail // per_worker)
    if cap < int(requested) and rank == 0:
        logging.warning(
            "%s: capping num_workers %s -> %s (RLIMIT_NOFILE soft=%s, ~%s fds open). "
            "Use ``ulimit -n 4096`` or lower NUM_WORKERS / BRANCH_DATALOADER_NUM_WORKERS if needed.",
            label,
            requested,
            cap,
            soft,
            n_open,
        )
    return cap


def _shutdown_dataloader_workers(loader) -> None:
    if loader is None or getattr(loader, "num_workers", 0) <= 0:
        return
    it = getattr(loader, "_iterator", None)
    if it is not None and hasattr(it, "_shutdown_workers"):
        try:
            it._shutdown_workers()
        except Exception:
            pass
    try:
        loader._iterator = None
    except Exception:
        pass


def train_joint_outcome_prediction(train_ds, val_loader, model, cfg,
                                   outcome_class_weights,
                                   protocol_to_idx, teacher_cls_df, mc_iteration,
                                   h_chem_cache=None):
    """
    Phase 2 (Outcome prediction): map learned representations → 4-class outcome + AC50.
    Loss = L_outcome (4-class CrossEntropyLoss with optional class weights, ignore_index=-1) + λ_ac50 * L_ac50.
    CrossEntropyLoss is used for MC runs; balanced sampling (inactive_ratio) already adjusts class frequency.
    If h_chem_cache is provided, use it when ChemBERTa is frozen for outcome training.

    Early stopping: OUTCOME_EARLY_STOP_METRIC ``loss`` (min val loss) or ``macro_f1`` (max 4-class macro-F1 on val).
    Best weights are restored before return.
    """
    import torch.distributed as dist
    if dist.is_initialized():
        rank = dist.get_rank()
    else:
        rank = 0

    device = cfg.DEVICE
    model_module = model.module if hasattr(model, 'module') else model
    train_sampler_joint = None
    batch_size_outcome = getattr(cfg, "BATCH_SIZE_OUTCOME", cfg.BATCH_SIZE)
    nw_joint = int(cfg.NUM_WORKERS)
    dl_seed_joint = int(getattr(cfg, "SEED", 42)) + int(mc_iteration)
    is_ddp_joint = bool(getattr(cfg, "DDP", False))
    repro_joint = make_train_dataloader_repro_kwargs(dl_seed_joint, nw_joint, include_generator=not is_ddp_joint)
    dl_common_joint = {
        "num_workers": nw_joint,
        "pin_memory": cfg.PIN_MEMORY,
        "persistent_workers": cfg.PERSISTENT_WORKERS,
        "prefetch_factor": cfg.PREFETCH_FACTOR,
    }
    if is_ddp_joint:
        train_sampler_joint = DistributedSampler(train_ds, num_replicas=dist.get_world_size(), rank=dist.get_rank(), shuffle=True)
        train_loader = DataLoader(
            train_ds, batch_size=batch_size_outcome, shuffle=False, sampler=train_sampler_joint, collate_fn=collate_fn,
            **dl_common_joint,
            **repro_joint,
        )
    else:
        train_loader = DataLoader(
            train_ds, batch_size=batch_size_outcome, shuffle=True, collate_fn=collate_fn,
            **dl_common_joint,
            **repro_joint,
        )

    chemberta_params = []
    other_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "chemberta" in name:
            chemberta_params.append(p)
        else:
            other_params.append(p)

    optimizer = torch.optim.AdamW(
        [
            {"params": other_params, "lr": cfg.LEARNING_RATE, "weight_decay": cfg.WEIGHT_DECAY},
            {"params": chemberta_params, "lr": cfg.CHEMBERTA_LR, "weight_decay": 0.0},
        ],
    )

    # Loss: CrossEntropyLoss (with optional class weights). With balanced sampling (inactive = 2*active),
    # extra focal weighting can over-emphasize rare classes and hurt precision; CE is more stable.
    if outcome_class_weights is not None:
        outcome_class_weights = outcome_class_weights.to(device)
    outcome_loss_fn = nn.CrossEntropyLoss(weight=outcome_class_weights, ignore_index=-1, reduction="mean")
    scaler = get_scaler() if cfg.USE_AMP else None
    early_stop_metric = getattr(cfg, "OUTCOME_EARLY_STOP_METRIC", "loss").strip().lower()
    best_val_loss = float("inf")
    best_val_macro_f1 = -1.0
    patience_counter = 0
    best_state = None
    use_shuffle_dr = getattr(cfg, "USE_SHUFFLE_DR_PROTOCOL", False)
    
    lambda_ac50 = getattr(cfg, "AC50_LOSS_WEIGHT", 1.0)
    mse_loss = nn.MSELoss(reduction="mean")
    
    for epoch in range(cfg.MAX_EPOCHS_OUTCOME):
        if train_sampler_joint is not None:
            train_sampler_joint.set_epoch(epoch)
        freeze = bool(getattr(cfg, "FREEZE_CHEMBERTA_OUTCOME", False))
        model_module.set_chemberta_freeze(freeze)
        use_cache_epoch = freeze

        model.train()
        train_losses = []
        train_outcome_losses = []

        for batch in train_loader:
            if use_shuffle_dr:
                shuffle_dr_and_protocol_in_batch(batch)
            smiles = batch['smiles']
            protocol_idx = batch['protocol_indices'].to(device, non_blocking=True)
            outcome_labels = batch["outcome_label"].to(device, non_blocking=True)
            ac50_log = batch["ac50_log"].to(device, non_blocking=True)
            assay_meta = batch.get("assay_meta_idxs")
            if assay_meta is not None:
                assay_meta = assay_meta.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            cache_this_epoch = (h_chem_cache if use_cache_epoch else None)
            autocast_ctx = get_autocast() if cfg.USE_AMP else get_autocast_disabled()
            with autocast_ctx:
                outcome_logits, ac50_pred, _ = model(
                    smiles, protocol_idx, h_chem_cache=cache_this_epoch, assay_meta_idxs=assay_meta
                )

                # Outcome loss (4-class; ignore_index=-1 for unknown)
                L_outcome = outcome_loss_fn(outcome_logits, outcome_labels)

                # AC50 loss (only samples with valid AC50)
                valid_ac50 = ~torch.isnan(ac50_log)
                if valid_ac50.any():
                    L_ac50 = mse_loss(ac50_pred[valid_ac50], ac50_log[valid_ac50])
                else:
                    L_ac50 = torch.tensor(0.0, device=device)

                # Combined loss
                loss = L_outcome + lambda_ac50 * L_ac50
            
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            
            train_losses.append(loss.item())
            train_outcome_losses.append(L_outcome.item())
        
        avg_train_loss = np.mean(train_losses)
        avg_train_outcome = np.mean(train_outcome_losses)
        if val_loader is not None:
            model.eval()
            val_losses = []
            val_ac50_losses = []
            val_y_true = []
            val_y_pred = []
            with torch.no_grad():
                for batch in val_loader:
                    if use_shuffle_dr:
                        shuffle_dr_and_protocol_in_batch(batch)
                    smiles = batch['smiles']
                    protocol_idx = batch['protocol_indices'].to(device)
                    outcome_labels = batch["outcome_label"].to(device)
                    ac50_log = batch["ac50_log"].to(device)
                    assay_meta = batch.get("assay_meta_idxs")
                    if assay_meta is not None:
                        assay_meta = assay_meta.to(device)
                    cache_this_epoch = (h_chem_cache if use_cache_epoch else None)
                    autocast_ctx = get_autocast() if cfg.USE_AMP else get_autocast_disabled()
                    with autocast_ctx:
                        outcome_logits, ac50_pred, _ = model(
                            smiles, protocol_idx, h_chem_cache=cache_this_epoch, assay_meta_idxs=assay_meta
                        )
                        L_outcome = outcome_loss_fn(outcome_logits, outcome_labels)
                        valid_ac50 = ~torch.isnan(ac50_log)
                        L_ac50 = mse_loss(ac50_pred[valid_ac50], ac50_log[valid_ac50]) if valid_ac50.any() else torch.tensor(0.0, device=device)
                        loss = L_outcome + lambda_ac50 * L_ac50
                    val_losses.append(loss.item())
                    val_ac50_losses.append(L_ac50.item() if valid_ac50.any() else 0.0)
                    if early_stop_metric == "macro_f1":
                        pred = outcome_logits.argmax(dim=-1)
                        val_y_true.append(outcome_labels.detach().cpu().numpy())
                        val_y_pred.append(pred.detach().cpu().numpy())
            avg_val_loss = np.mean(val_losses)
            avg_val_outcome = np.mean([loss - lambda_ac50 * ac for loss, ac in zip(val_losses, val_ac50_losses)]) if val_losses else np.nan
            avg_val_ac50 = np.mean(val_ac50_losses) if val_ac50_losses else np.nan
            val_macro_f1 = np.nan
            if early_stop_metric == "macro_f1" and val_y_true:
                yt = np.concatenate(val_y_true)
                yp = np.concatenate(val_y_pred)
                vmask = (yt >= 0) & (yt <= 3)
                val_macro_f1 = (
                    support_aware_macro_f1(yt[vmask], yp[vmask], OUTCOME_LABELS)
                    if vmask.sum() > 0
                    else 0.0
                )
            if (epoch + 1) % 2 == 0 and rank == 0:
                extra = f", val_macro_f1={val_macro_f1:.4f}" if early_stop_metric == "macro_f1" and np.isfinite(val_macro_f1) else ""
                logging.info(
                    f"    Epoch {epoch+1}/{cfg.MAX_EPOCHS_OUTCOME}: "
                    f"train_loss={avg_train_loss:.4f} (outcome={avg_train_outcome:.4f}), "
                    f"val_loss={avg_val_loss:.4f} (outcome≈{avg_val_outcome:.4f}, ac50={avg_val_ac50:.4f}){extra}"
                )
            if early_stop_metric == "macro_f1":
                improved = np.isfinite(val_macro_f1) and val_macro_f1 > best_val_macro_f1
            else:
                improved = avg_val_loss < best_val_loss
            if improved:
                best_val_loss = avg_val_loss
                if early_stop_metric == "macro_f1":
                    best_val_macro_f1 = float(val_macro_f1)
                patience_counter = 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= cfg.PATIENCE:
                    if rank == 0:
                        logging.info(
                            f"    Early stopping at epoch {epoch+1} (metric={early_stop_metric})"
                        )
                    break
        else:
            best_val_loss = avg_train_loss
            if (epoch + 1) % 5 == 0 and rank == 0:
                logging.info(
                    f"    Outcome epoch {epoch+1}/{cfg.MAX_EPOCHS_OUTCOME}: "
                    f"train_loss={avg_train_loss:.4f} (outcome={avg_train_outcome:.4f})"
                )
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if rank == 0:
            logging.info(
                f"    Restored best Phase 2 checkpoint (early_stop={early_stop_metric}, best_val_loss={best_val_loss:.4f}"
                + (f", best_val_macro_f1={best_val_macro_f1:.4f}" if early_stop_metric == "macro_f1" else "")
                + ")."
            )
    return best_val_loss


def evaluate_outcome_model(model, data_loader, cfg, split_name='test', h_chem_cache=None):
    """Evaluate flat 4-class outcome model and return probabilities with metadata. If h_chem_cache provided, use it."""
    model.eval()
    device = cfg.DEVICE

    outcome_true_all = []
    outcome_pred_all = []
    outcome_probs_all = []

    # Metadata for per-protocol and per-chemical analysis
    smiles_all = []
    protocol_names_all = []
    ac50_pred_all = []
    ac50_obs_all = []

    with torch.no_grad():
        for batch in data_loader:
            smiles = batch['smiles']
            protocol_names = batch['protocol_names']
            protocol_idx = batch['protocol_indices'].to(device)
            outcome_true = batch["outcome_label"].to(device)
            ac50_log = batch["ac50_log"].to(device)
            assay_meta = batch.get("assay_meta_idxs")
            if assay_meta is not None:
                assay_meta = assay_meta.to(device)

            autocast_ctx = get_autocast() if cfg.USE_AMP else get_autocast_disabled()
            with autocast_ctx:
                outcome_logits, ac50_pred, _ = model(
                    smiles, protocol_idx, h_chem_cache=h_chem_cache, assay_meta_idxs=assay_meta
                )

            # Get probabilities and predictions
            outcome_probs = torch.softmax(outcome_logits, dim=1)
            outcome_pred = outcome_logits.argmax(dim=1)

            outcome_true_all.extend(outcome_true.cpu().numpy())
            outcome_pred_all.extend(outcome_pred.cpu().numpy())
            outcome_probs_all.append(outcome_probs.cpu().numpy())

            # Store metadata and AC50 (log10 scale): predicted and observed
            smiles_all.extend(smiles)
            protocol_names_all.extend(protocol_names)
            ac50_pred_all.append(ac50_pred.cpu().numpy())
            ac50_obs_all.append(ac50_log.cpu().numpy())

    # Concatenate all probabilities and AC50
    outcome_probs_all = np.concatenate(outcome_probs_all, axis=0)
    ac50_pred_all = np.concatenate(ac50_pred_all, axis=0)
    ac50_obs_all = np.concatenate(ac50_obs_all, axis=0)

    return (np.array(outcome_true_all), np.array(outcome_pred_all), outcome_probs_all,
            smiles_all, protocol_names_all, ac50_pred_all, ac50_obs_all)


def filter_external_smiles(df, filter_parse=True, filter_mw=None, filter_heavy_atoms=None):
    """
    Filter external DataFrame by SMILES: drop null/empty, then optionally keep only parseable,
    and optionally by MW and heavy-atom range. Returns (filtered_df, n_dropped_dict).
    """
    df = df[df['SMILES'].notna()].copy()
    df['SMILES'] = df['SMILES'].astype(str).str.strip()
    df = df[df['SMILES'].str.len() > 0].copy()
    if not filter_parse and filter_mw is None and filter_heavy_atoms is None:
        return df, {}
    keep = np.ones(len(df), dtype=bool)
    drop_reasons = {'unparseable': 0, 'mw_out_of_range': 0, 'heavy_atoms_out_of_range': 0}
    for i in range(len(df)):
        smi = df['SMILES'].iloc[i]
        try:
            mol = Chem.MolFromSmiles(smi) if filter_parse else None
        except Exception:
            mol = None
        if filter_parse:
            if mol is None:
                keep[i] = False
                drop_reasons['unparseable'] += 1
                continue
        if mol is None and (filter_mw or filter_heavy_atoms):
            try:
                mol = Chem.MolFromSmiles(smi)
            except Exception:
                mol = None
        if mol is None and (filter_mw or filter_heavy_atoms):
            keep[i] = False
            drop_reasons['unparseable'] += 1
            continue
        if mol is not None:
            try:
                if filter_mw is not None:
                    mw = Descriptors.ExactMolWt(mol)
                    if mw < filter_mw[0] or mw > filter_mw[1]:
                        keep[i] = False
                        drop_reasons['mw_out_of_range'] += 1
                        continue
                if filter_heavy_atoms is not None:
                    na = mol.GetNumHeavyAtoms()
                    if na < filter_heavy_atoms[0] or na > filter_heavy_atoms[1]:
                        keep[i] = False
                        drop_reasons['heavy_atoms_out_of_range'] += 1
            except Exception:
                keep[i] = False
                drop_reasons['unparseable'] += 1
    df = df.loc[keep].reset_index(drop=True)
    return df, drop_reasons


def load_and_filter_external(cfg):
    """
    Load external CSV and apply SMILES filtering once (before MC loop).
    Returns (external_df, drop_reasons) or (None, None) if file missing / empty after filter.
    """
    external_path = getattr(cfg, "EXTERNAL_DATA_PATH", None)
    if external_path is None or str(external_path).strip() == "":
        logging.warning("  EXTERNAL_DATA_PATH unset; external prediction disabled.")
        return None, None
    if not Path(external_path).exists():
        logging.warning(f"  External data not found: {external_path}; external prediction disabled.")
        return None, None
    external_df = pd.read_csv(external_path, low_memory=False)
    for col in ['DTXSID', 'PREFERRED_NAME', 'CASRN', 'SMILES']:
        if col not in external_df.columns:
            logging.warning(f"  External CSV missing column '{col}'; external prediction disabled.")
            return None, None
    external_df = external_df[external_df['SMILES'].notna()].copy()
    external_df['SMILES'] = external_df['SMILES'].astype(str).str.strip()
    external_df = external_df[external_df['SMILES'].str.len() > 0].copy()
    after_null = len(external_df)
    if after_null == 0:
        logging.warning("  No valid SMILES in external data; external prediction disabled.")
        return None, None
    filter_parse = getattr(cfg, 'EXTERNAL_FILTER_PARSE', True)
    filter_mw = getattr(cfg, 'EXTERNAL_FILTER_MW', None)
    filter_heavy = getattr(cfg, 'EXTERNAL_FILTER_HEAVY_ATOMS', None)
    external_df, drop_reasons = filter_external_smiles(
        external_df, filter_parse=filter_parse,
        filter_mw=filter_mw, filter_heavy_atoms=filter_heavy
    )
    if drop_reasons:
        logging.info(f"  External SMILES filtering: dropped {after_null - len(external_df):,} rows "
                     f"(unparseable: {drop_reasons.get('unparseable', 0):,}, "
                     f"MW out of range: {drop_reasons.get('mw_out_of_range', 0):,}, "
                     f"heavy atoms out of range: {drop_reasons.get('heavy_atoms_out_of_range', 0):,})")
    if len(external_df) == 0:
        logging.warning("  No rows left after SMILES filtering; external prediction disabled.")
        return None, None
    return external_df, drop_reasons


def predict_external_one_iter(model, external_df, protocol_names, protocol_to_idx, cfg, h_chem_cache=None):
    """
    One MC iteration: run model on external_df (all chemicals × all protocols).
    Returns (out_probs, out_ac50). If h_chem_cache provided, use it.
    """
    n_chem = len(external_df)
    n_proto = len(protocol_names)
    device = cfg.DEVICE
    batch_size = getattr(cfg, 'EXTERNAL_BATCH_SIZE', cfg.BATCH_SIZE)
    chunk_size = getattr(cfg, 'EXTERNAL_CHUNK_SIZE', 5000)
    model.eval()
    out_probs = np.zeros((n_chem, n_proto, 4), dtype=np.float32)
    out_ac50 = np.zeros((n_chem, n_proto), dtype=np.float32)
    with torch.no_grad():
        for chunk_start in range(0, n_chem, chunk_size):
            chunk_end = min(chunk_start + chunk_size, n_chem)
            chunk_df = external_df.iloc[chunk_start:chunk_end].reset_index(drop=True)
            n_chunk = len(chunk_df)
            pairs_smiles = []
            pairs_proto_idx = []
            for _, row in chunk_df.iterrows():
                smi = row['SMILES']
                for pname in protocol_names:
                    pairs_smiles.append(smi)
                    pairs_proto_idx.append(protocol_to_idx[pname])
            outcome_probs_list = []
            ac50_list = []
            for start in range(0, len(pairs_smiles), batch_size):
                end = min(start + batch_size, len(pairs_smiles))
                smi_batch = pairs_smiles[start:end]
                proto_batch = torch.tensor(pairs_proto_idx[start:end], dtype=torch.long, device=device)
                outcome_logits, ac50_pred, _ = model(smi_batch, proto_batch, h_chem_cache=h_chem_cache)
                outcome_probs_list.append(torch.softmax(outcome_logits, dim=1).cpu().numpy())
                ac50_list.append(ac50_pred.cpu().numpy())
            outcome_probs = np.concatenate(outcome_probs_list, axis=0)  # (N, 4) = inactive, agonist, antagonist, cytotoxic
            ac50_flat = np.concatenate(ac50_list, axis=0)
            # CSV order: prob_agonist, prob_antagonist, prob_cytotoxic, prob_inactive
            four = np.stack([
                outcome_probs[:, 1], outcome_probs[:, 2], outcome_probs[:, 3], outcome_probs[:, 0]
            ], axis=1)
            four = four.reshape(n_chunk, n_proto, 4)
            out_probs[chunk_start:chunk_end, :, :] = four
            out_ac50[chunk_start:chunk_end, :] = ac50_flat.reshape(n_chunk, n_proto)
    return out_probs, out_ac50


def update_running_mean_m2(running_mean, running_M2, n_iters, new_probs):
    """Welford online update: running_mean and running_M2 for variance (sample std)."""
    new = new_probs.astype(np.float64)
    n_iters += 1
    delta = new - running_mean
    running_mean += delta / n_iters
    running_M2 += delta * (new - running_mean)
    return n_iters


def write_external_predictions_csv(external_df, protocol_names, running_mean, running_M2, n_iters, cfg,
                                   running_mean_ac50=None, running_M2_ac50=None, output_suffix=None):
    """
    Write external_predictions CSV: one row per chemical.
    Columns: DTXSID, PREFERRED_NAME, CASRN, SMILES, prob_agonist, ..., prob_inactive.
    Probabilities are mean ± SD over protocols and MC iterations (format "mean(±sd)").
    output_suffix: if set (e.g. "checkpoint_3"), file is external_predictions_checkpoint_3.csv; else external_predictions.csv.
    """
    n_chem, n_proto, _ = running_mean.shape
    if n_iters > 1:
        std_over_mc = np.sqrt(running_M2 / (n_iters - 1))
    else:
        std_over_mc = np.zeros_like(running_mean)
    std_over_mc = np.nan_to_num(std_over_mc, nan=0.0)
    fmt = lambda m, s: f"{m:.3f}(±{s:.3f})"
    mean_per_chem = running_mean.mean(axis=1)
    std_per_chem = std_over_mc.mean(axis=1)
    out_dict = {
        'DTXSID': external_df['DTXSID'].values,
        'PREFERRED_NAME': external_df['PREFERRED_NAME'].values,
        'CASRN': external_df['CASRN'].values,
        'SMILES': external_df['SMILES'].values,
        'prob_agonist': [fmt(mean_per_chem[i, 0], std_per_chem[i, 0]) for i in range(n_chem)],
        'prob_antagonist': [fmt(mean_per_chem[i, 1], std_per_chem[i, 1]) for i in range(n_chem)],
        'prob_cytotoxic': [fmt(mean_per_chem[i, 2], std_per_chem[i, 2]) for i in range(n_chem)],
        'prob_inactive': [fmt(mean_per_chem[i, 3], std_per_chem[i, 3]) for i in range(n_chem)],
    }
    out = pd.DataFrame(out_dict)
    basename = "external_predictions" + (f"_{output_suffix}" if output_suffix else "") + ".csv"
    output_path = cfg.RESULT_DIR / basename
    out.to_csv(output_path, index=False)
    logging.info(f"  External: wrote {basename} (n={len(out):,} rows, mean ± SD over {n_iters} foundation MC iter)")


def compute_per_group_metrics(outcome_true, outcome_pred, group_labels, group_name='group',
                              ac50_obs=None, ac50_pred=None):
    """
    Compute 4-class outcome metrics grouped by a categorical variable (e.g., protocol or chemical).
    outcome_true, outcome_pred: 0=inactive, 1=agonist, 2=antagonist, 3=cytotoxic; -1 ignored.
    Returns DataFrame with columns: [group_name, n_samples, mech3_acc, mech3_f1_macro, ac50_pearson_r (if given)]
    """
    from sklearn.metrics import accuracy_score

    outcome_true = np.asarray(outcome_true)
    outcome_pred = np.asarray(outcome_pred)
    unique_groups = sorted(set(group_labels))
    results = []

    for group in unique_groups:
        mask = np.array([g == group for g in group_labels])
        if not mask.any():
            continue
        vt = outcome_true[mask]
        vp = outcome_pred[mask]
        valid = (vt >= 0) & (vt <= 3) & (vp >= 0) & (vp <= 3)
        if valid.sum() > 0:
            m3a = accuracy_score(vt[valid], vp[valid])
            m3f = support_aware_macro_f1(vt[valid], vp[valid], OUTCOME_LABELS)
        else:
            m3a = np.nan
            m3f = np.nan

        ac50_r = np.nan
        if ac50_obs is not None and ac50_pred is not None:
            o = np.asarray(ac50_obs, dtype=np.float64).flatten()
            p = np.asarray(ac50_pred, dtype=np.float64).flatten()
            o_g = o[mask]
            p_g = p[mask]
            v = np.isfinite(o_g) & np.isfinite(p_g)
            if v.sum() >= 2:
                o_g = o_g[v]
                p_g = p_g[v]
                if np.ptp(o_g) != 0 and np.ptp(p_g) != 0:
                    cc = np.corrcoef(o_g, p_g)[0, 1]
                    ac50_r = cc if np.isfinite(cc) else np.nan

        row = {
            group_name: group,
            'n_samples': mask.sum(),
            'mech3_acc': m3a,
            'mech3_f1_macro': m3f,
        }
        if ac50_obs is not None and ac50_pred is not None:
            row['ac50_pearson_r'] = ac50_r
        results.append(row)

    return pd.DataFrame(results)


def _fmt_mean_sd(mean_val, std_val):
    """Format as 'mean (±sd)' with .3f, or 'NA' if mean is nan."""
    if pd.isna(mean_val) or not np.isfinite(mean_val):
        return "NA"
    if std_val is not None and np.isfinite(std_val):
        return f"{mean_val:.3f} (±{std_val:.3f})"
    return f"{mean_val:.3f} (±-)"


def aggregate_mc_group_metrics(mc_group_results, group_name='group'):
    """
    Aggregate per-group metrics across MC iterations. Outputs one column per metric
    as "mean (±sd)" with .3f precision, or "NA" when no valid values (e.g. mechanism when inactive).
    Includes ac50_pearson_r (pred vs obs log10 AC50) if present.
    """
    all_results = []
    for iter_idx, df in enumerate(mc_group_results):
        df = df.copy()
        df['mc_iteration'] = iter_idx
        all_results.append(df)
    
    combined = pd.concat(all_results, ignore_index=True)
    
    metric_cols = ['mech3_acc', 'mech3_f1_macro']
    if 'ac50_pearson_r' in combined.columns:
        metric_cols = metric_cols + ['ac50_pearson_r']
    
    agg_dict = {'n_samples': 'mean'}
    for m in metric_cols:
        if m in combined.columns:
            agg_dict[m] = ['mean', 'std']
    
    summary = combined.groupby(group_name).agg(agg_dict).reset_index()
    # Flatten: group_name, n_samples_mean, then for each metric mean, std
    flat_cols = [group_name, 'n_samples_mean']
    for m in metric_cols:
        if m in agg_dict:
            flat_cols.extend([f'{m}_mean', f'{m}_std'])
    summary.columns = flat_cols
    
    # Build output with one column per metric: "mean (±sd)" or "NA", plus raw mean/std for sorting and logging
    out = pd.DataFrame()
    out[group_name] = summary[group_name]
    out['n_samples'] = summary['n_samples_mean'].round(3)
    out['n_samples_mean'] = summary['n_samples_mean']
    
    for m in metric_cols:
        mean_col = f'{m}_mean'
        std_col = f'{m}_std'
        if mean_col not in summary.columns:
            continue
        out[m] = summary.apply(
            lambda r: _fmt_mean_sd(r[mean_col], r[std_col] if std_col in r else None),
            axis=1
        )
        out[mean_col] = summary[mean_col]
        if std_col in summary.columns:
            out[std_col] = summary[std_col]
    
    return out


def to_final_labels(activity_true, activity_pred, mechanism_true, mechanism_pred, indices=None):
    """Build final labels: 0=agonist, 1=antagonist, 2=cytotoxic, 4=inactive, -1=ignored. Returns (final_true, final_pred) as lists."""
    if indices is None:
        indices = range(len(activity_true))
    final_true = []
    final_pred = []
    for i in indices:
        if activity_true[i] == -1:
            continue
        if activity_true[i] == 0:
            true_label = 4
        elif mechanism_true[i] == -1:
            continue
        else:
            true_label = mechanism_true[i]  # 0,1,2 (active); 3 only when activity=0
        if activity_pred[i] == 0:
            pred_label = 4
        elif mechanism_pred[i] == -1:
            pred_label = -1
        else:
            pred_label = mechanism_pred[i]
        final_true.append(true_label)
        final_pred.append(pred_label)
    return final_true, final_pred


def get_final_label_true(activity, mechanism):
    """
    Final label:
      0 = agonist
      1 = antagonist
      2 = cytotoxic
      4 = inactive
     -1 = unknown / ignored
    """
    if activity == -1:
        return -1
    if activity == 0:
        return 4
    if mechanism == -1:
        return -1
    return mechanism


def _append_branch_head_sections_to_file(
    f,
    activity_true,
    activity_pred,
    mech_true,
    mech_pred,
    branch_is_mech=None,
    nonmech_true=None,
    nonmech_pred=None,
):
    """Append branch-conditioned head blocks: activity (by Mode), mechanism (mech Mode), non-mech 2-class (non-mech Mode).

    When ``branch_is_mech`` is None, uses legacy single pooled activity + mechanism sections (same as older reports).
    """
    at = np.asarray(activity_true).ravel()
    ap = np.asarray(activity_pred).ravel()
    mt = np.asarray(mech_true).ravel()
    mp = np.asarray(mech_pred).ravel()
    br = np.asarray(branch_is_mech).ravel() if branch_is_mech is not None else None
    nt = np.asarray(nonmech_true).ravel() if nonmech_true is not None else None
    np_ = np.asarray(nonmech_pred).ravel() if nonmech_pred is not None else None
    if br is not None and br.shape[0] != at.shape[0]:
        br = None
    if nt is not None and nt.shape[0] != at.shape[0]:
        nt = None
    if np_ is not None and np_.shape[0] != at.shape[0]:
        np_ = None

    def _write_act_bin(title: str, mask: np.ndarray) -> None:
        f.write(title + "\n")
        f.write("-" * 70 + "\n\n")
        if mask.sum() == 0:
            f.write("(no rows in this subset)\n\n")
            return
        atb, apb = at[mask], ap[mask]
        f.write(
            classification_report(
                atb, apb, labels=[0, 1], target_names=["inactive", "active"], digits=4, zero_division=0
            )
        )
        cm = confusion_matrix(atb, apb, labels=[0, 1])
        f.write("\nCONFUSION MATRIX (rows=true, cols=pred):\n")
        f.write(f"{'':12s} {'inactive':>12s} {'active':>12s}\n")
        for i, name in enumerate(["inactive", "active"]):
            f.write(f"{name:12s} {cm[i, 0]:12d} {cm[i, 1]:12d}\n")
        f.write("\n")

    f.write("\n\n" + "=" * 70 + "\n\n")
    m_bin = (at >= 0) & (at <= 1)
    mech_names = ["agonist", "antagonist", "cytotoxic"]

    if br is None:
        f.write("2) ACTIVITY HEAD — binary (true inactive=0 vs active=1; activity_label=-1 excluded)\n")
        f.write("-" * 70 + "\n\n")
        if m_bin.sum() == 0:
            f.write("(no rows with valid activity labels)\n\n")
        else:
            atb, apb = at[m_bin], ap[m_bin]
            f.write(
                classification_report(
                    atb, apb, labels=[0, 1], target_names=["inactive", "active"], digits=4, zero_division=0
                )
            )
            cm = confusion_matrix(atb, apb, labels=[0, 1])
            f.write("\nCONFUSION MATRIX (rows=true, cols=pred):\n")
            f.write(f"{'':12s} {'inactive':>12s} {'active':>12s}\n")
            for i, name in enumerate(["inactive", "active"]):
                f.write(f"{name:12s} {cm[i, 0]:12d} {cm[i, 1]:12d}\n")
            f.write("\n")
        f.write("\n3) MECHANISM HEAD — true actives only\n")
        f.write("-" * 70 + "\n\n")
        m_mech = m_bin & (at == 1) & (mt >= 0) & (mt <= 2)
        if m_mech.sum() == 0:
            f.write("(no true-active rows with valid mechanism labels)\n")
        else:
            mtrue, mpred = mt[m_mech], mp[m_mech]
            report_m, _ = support_aware_multiclass_report(
                mtrue,
                mpred,
                candidate_labels=[0, 1, 2],
                target_names=mech_names,
                digits=4,
            )
            f.write(report_m)
            cm2 = confusion_matrix(mtrue, mpred, labels=[0, 1, 2])
            f.write("\nCONFUSION MATRIX (rows=true, cols=pred):\n")
            f.write(f"{'':12s}" + "".join(f"{n:>12s}" for n in mech_names) + "\n")
            for i, name in enumerate(mech_names):
                f.write(f"{name:12s}" + "".join(f"{cm2[i, j]:12d}" for j in range(3)) + "\n")
        f.write("\n")
        return

    f.write("2) ASSAY-POSITIVE HEAD — by Mode (branch-conditioned)\n\n")
    _write_act_bin("2a) Mechanism Mode — binary inactive vs assay-positive", m_bin & (br == 1))
    _write_act_bin("2b) Non-mechanism Mode — binary inactive vs assay-positive", m_bin & (br == 0))

    f.write("3) MECHANISM HEAD (3-class agonist / antagonist / cytotoxic) — mechanism Mode, true actives only\n")
    f.write("-" * 70 + "\n\n")
    m_mech = m_bin & (br == 1) & (at == 1) & (mt >= 0) & (mt <= 2)
    if m_mech.sum() == 0:
        f.write("(no true-active rows with valid mechanism labels on mechanism branch)\n\n")
    else:
        mtrue, mpred = mt[m_mech], mp[m_mech]
        report_m, _ = support_aware_multiclass_report(
            mtrue,
            mpred,
            candidate_labels=[0, 1, 2],
            target_names=mech_names,
            digits=4,
        )
        f.write(report_m)
        cm2 = confusion_matrix(mtrue, mpred, labels=[0, 1, 2])
        f.write("\nCONFUSION MATRIX (rows=true, cols=pred):\n")
        f.write(f"{'':12s}" + "".join(f"{n:>12s}" for n in mech_names) + "\n")
        for i, name in enumerate(mech_names):
            f.write(f"{name:12s}" + "".join(f"{cm2[i, j]:12d}" for j in range(3)) + "\n")
        f.write("\n")

    f.write("4) NON-MECHANISM HEAD (2-class active vs inactive) — non-mechanism Mode, valid labels only\n")
    f.write("-" * 70 + "\n\n")
    if nt is None or np_ is None:
        f.write("(nonmech_true / nonmech_pred not provided; skipped)\n\n")
    else:
        m_non = (br == 0) & (nt >= 0) & (nt <= 1) & (np_ >= 0) & (np_ <= 1)
        if m_non.sum() == 0:
            f.write("(no rows with valid non-mechanism head labels)\n\n")
        else:
            tnv, pnv = nt[m_non], np_[m_non]
            f.write(
                classification_report(
                    tnv,
                    pnv,
                    labels=[0, 1],
                    target_names=["active", "inactive"],
                    digits=4,
                    zero_division=0,
                )
            )
            cm3 = confusion_matrix(tnv, pnv, labels=[0, 1])
            f.write("\nCONFUSION MATRIX (rows=true, cols=pred):\n")
            f.write(f"{'':12s} {'active':>12s} {'inactive':>12s}\n")
            for i, name in enumerate(["active", "inactive"]):
                f.write(f"{name:12s} {cm3[i, 0]:12d} {cm3[i, 1]:12d}\n")
            f.write("\n")


def support_aware_multiclass_report(
    y_true,
    y_pred,
    *,
    candidate_labels,
    target_names,
    digits: int = 4,
):
    """Classification report whose averages include only classes with true support.

    This is intended for protocol-specific mechanism evaluation, where the valid task may be
    agonist+inactive or antagonist+inactive rather than all three mechanism classes. Predicted-only
    classes remain errors in the micro average and should remain visible in the confusion matrix,
    but they do not add a zero-support class to the macro/weighted denominator.
    """
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    labels_all = [int(x) for x in candidate_labels]
    names_all = [str(x) for x in target_names]
    supported = [label for label in labels_all if np.any(yt == label)]
    if not supported:
        return "(no classes with true support)\n", []

    name_by_label = dict(zip(labels_all, names_all))
    names = [name_by_label[label] for label in supported]
    precision, recall, f1, support = precision_recall_fscore_support(
        yt, yp, labels=supported, average=None, zero_division=0
    )
    total = int(yt.size)
    # For single-label multiclass classification, micro P/R/F1 equals accuracy. Computing it
    # from all rows ensures predictions into a true-unsupported class are still counted as errors.
    micro = float(np.mean(yt == yp)) if total else float("nan")
    macro = (
        float(np.mean(precision)),
        float(np.mean(recall)),
        float(np.mean(f1)),
    )
    weighted = (
        float(np.average(precision, weights=support)),
        float(np.average(recall, weights=support)),
        float(np.average(f1, weights=support)),
    )

    name_width = max(12, max(len(name) for name in names), len("weighted avg"))
    value_width = max(9, digits + 5)
    lines = [
        f"Averages use {len(supported)} true-supported class(es): {', '.join(names)}.\n",
        "Predicted-only classes remain micro-average errors and remain visible in the confusion matrix.\n\n",
        f"{'':>{name_width}} {'precision':>{value_width}} {'recall':>{value_width}} "
        f"{'f1-score':>{value_width}} {'support':>{value_width}}\n\n",
    ]
    for name, p, r, f1_value, n in zip(names, precision, recall, f1, support):
        lines.append(
            f"{name:>{name_width}} {p:>{value_width}.{digits}f} {r:>{value_width}.{digits}f} "
            f"{f1_value:>{value_width}.{digits}f} {int(n):>{value_width}d}\n"
        )
    lines.extend(
        [
            "\n",
            f"{'micro avg':>{name_width}} {micro:>{value_width}.{digits}f} "
            f"{micro:>{value_width}.{digits}f} {micro:>{value_width}.{digits}f} {total:>{value_width}d}\n",
            f"{'macro avg':>{name_width}} {macro[0]:>{value_width}.{digits}f} "
            f"{macro[1]:>{value_width}.{digits}f} {macro[2]:>{value_width}.{digits}f} {total:>{value_width}d}\n",
            f"{'weighted avg':>{name_width}} {weighted[0]:>{value_width}.{digits}f} "
            f"{weighted[1]:>{value_width}.{digits}f} {weighted[2]:>{value_width}.{digits}f} {total:>{value_width}d}\n",
        ]
    )
    return "".join(lines), supported


def support_aware_macro_f1(y_true, y_pred, candidate_labels):
    """Macro F1 over candidate classes that have nonzero true support."""
    yt = np.asarray(y_true).ravel()
    yp = np.asarray(y_pred).ravel()
    supported = [int(label) for label in candidate_labels if np.any(yt == int(label))]
    if not supported:
        return float("nan")
    return float(f1_score(yt, yp, labels=supported, average="macro", zero_division=0))


def generate_outcome_classification_report(outcome_true, outcome_pred,
                                          split_name, save_dir, iteration=None,
                                          outcome_probs_mean=None, outcome_probs_std=None,
                                          mc_iteration_predictions=None,
                                          branch_activity_true=None, branch_activity_pred=None,
                                          branch_mech_true=None, branch_mech_pred=None,
                                          branch_is_mech=None,
                                          branch_nonmech_true=None,
                                          branch_nonmech_pred=None,
                                          branch_mech_head_three_class: bool = False,
                                          write_outcome_report_txt: bool = True):
    """Outcome classification report.

    **Branch-conditioned runs** (``branch_is_mech`` aligned with ``outcome_true``): primary metrics are
    **flat outcome on mechanism-branch rows** (``mech3_acc``, ``mech3_f1_macro``; 4-way inactive/agonist/antagonist/cytotoxic) and **non-mechanism-branch 2-class**
    (``nonmech2_acc``, ``nonmech2_f1``; from CC2-derived ``branch_nonmech_true`` / ``branch_nonmech_pred`` when provided).
    Reference ``outcome_pred`` should carry flat outcome labels on mechanism rows and ``-1`` elsewhere.

    **Legacy (no branch routing):** ``mech3_*`` are pooled flat 4-class metrics over all rows with valid preds in 0–3;
    ``nonmech2_*`` are NaN.

    Optional branch head arrays: sections 2–4 append activity, mechanism-head, and non-mech-head details.

    ``final_*`` / ``activity_*`` mirror ``mech3_*`` for compatibility with older ensemble summaries.

    Written for each MC iteration (``test_outcome_report_iter{k}.txt``) and for ensemble (``iteration=None``),
    unless ``write_outcome_report_txt=False`` (metrics dict is still returned). The branch runner may pass
    ``write_outcome_report_txt=False`` on most iterations (``BRANCH_ITER_TEXT_REPORT_EVERY`` in ``config``).

    **Branch-conditioned:** the text file contains **only** sections 1a (mechanism branch, flat outcome reference)
    and 1b (non-mechanism branch, 2-class). Detailed binary activity and per-head matrices are in
    ``*_branch_diagnostics_iter*.txt``, not duplicated here.
    """
    outcome_true = np.asarray(outcome_true)
    outcome_pred = np.asarray(outcome_pred)
    valid = (outcome_true >= 0) & (outcome_true <= 3)
    nan = np.nan
    if valid.sum() == 0:
        return {
            'mech3_acc': nan, 'mech3_f1_macro': nan,
            'nonmech2_acc': nan, 'nonmech2_f1': nan,
            'final_acc': nan, 'final_f1': nan,
            'activity_acc': nan, 'activity_f1': nan, 'mechanism_acc': nan, 'mechanism_f1': nan,
        }
    br_full = np.asarray(branch_is_mech).ravel() if branch_is_mech is not None else None
    nm_arr = np.asarray(branch_nonmech_pred).ravel() if branch_nonmech_pred is not None else None
    nm_true_arr = np.asarray(branch_nonmech_true).ravel() if branch_nonmech_true is not None else None
    mech3_acc = mech3_f1_macro = nan
    nonmech2_acc = nonmech2_f1 = nan
    stratify = br_full is not None and len(br_full) == len(outcome_true)
    vt = vp = vp_valid = None

    if stratify:
        vm = (
            (outcome_true >= 0) & (outcome_true <= 3)
            & (br_full == 1)
            & (outcome_pred >= 0) & (outcome_pred <= 3)
        )
        if vm.sum() > 0:
            mech3_acc = accuracy_score(outcome_true[vm], outcome_pred[vm])
            mech3_f1_macro = support_aware_macro_f1(
                outcome_true[vm], outcome_pred[vm], OUTCOME_LABELS
            )
        if (
            nm_arr is not None
            and nm_true_arr is not None
            and len(nm_arr) == len(outcome_true)
            and len(nm_true_arr) == len(outcome_true)
        ):
            vn_nm = (
                (br_full == 0)
                & (nm_true_arr >= 0) & (nm_true_arr <= 1)
                & (nm_arr >= 0) & (nm_arr <= 1)
            )
            if vn_nm.sum() > 0:
                yt_b = (nm_true_arr[vn_nm] == _BR_NONMECH_ACTIVE).astype(int)
                yp_b = (nm_arr[vn_nm] == 0).astype(int)
                nonmech2_acc = accuracy_score(yt_b, yp_b)
                nonmech2_f1 = f1_score(yt_b, yp_b, pos_label=1, average='binary', zero_division=0)
        else:
            vn = (
                (outcome_true >= 0) & (outcome_true <= 3)
                & (br_full == 0)
                & (outcome_pred >= 0) & (outcome_pred <= 1)
            )
            if vn.sum() > 0:
                yt_b = (outcome_true[vn] >= 1).astype(int)
                yp_b = (outcome_pred[vn] >= 1).astype(int)
                nonmech2_acc = accuracy_score(yt_b, yp_b)
                nonmech2_f1 = f1_score(yt_b, yp_b, pos_label=1, average='binary', zero_division=0)
    else:
        vt = outcome_true[valid]
        vp = outcome_pred[valid]
        vp_valid = (vp >= 0) & (vp <= 3)
        if vp_valid.sum() == 0:
            mech3_acc = nan
            mech3_f1_macro = nan
        else:
            mech3_acc = accuracy_score(vt[vp_valid], vp[vp_valid])
            mech3_f1_macro = support_aware_macro_f1(
                vt[vp_valid], vp[vp_valid], OUTCOME_LABELS
            )
    # Write report file: every MC iteration (int >= 0) or ensemble (iteration=None).
    if iteration is None or (isinstance(iteration, int) and iteration >= 0):
        target_names = [OUTCOME_LABEL_NAMES[i] for i in OUTCOME_LABELS]
        if stratify:
            use_true = np.array([], dtype=outcome_true.dtype)
            use_pred = np.array([], dtype=outcome_pred.dtype)
            report = ""
            cm = np.zeros((4, 4), dtype=int)
        else:
            use_true = vt[vp_valid] if vp_valid.sum() > 0 else np.array([], dtype=vt.dtype)
            use_pred = vp[vp_valid] if vp_valid.sum() > 0 else np.array([], dtype=vp.dtype)
            if len(use_true) > 0:
                report, _ = support_aware_multiclass_report(
                    use_true,
                    use_pred,
                    candidate_labels=OUTCOME_LABELS,
                    target_names=target_names,
                    digits=4,
                )
            else:
                report = ""
            cm = confusion_matrix(use_true, use_pred, labels=OUTCOME_LABELS) if len(use_true) > 0 else np.zeros((4, 4), dtype=int)
        suffix = f"_iter{iteration}" if iteration is not None else ""
        report_path = save_dir / f"{split_name}_outcome_report{suffix}.txt"
        if write_outcome_report_txt:
            _report_ctx = open(report_path, "w")
        else:
            _report_ctx = contextlib.nullcontext(io.StringIO())
        with _report_ctx as f:
            title = f"{split_name.upper()} OUTCOME REPORT"
            if stratify:
                mech_desc = (
                    "mechanism 3-class head (flat ref) + non-mech 2-class"
                    if branch_mech_head_three_class
                    else "mechanism 4-class + non-mech 2-class"
                )
                title += f" (branch-level only: {mech_desc}; no pooled flat table)"
            f.write(title + "\n")
            f.write("=" * 70 + "\n\n")
            if outcome_probs_mean is not None and iteration is None:
                f.write("ENSEMBLE PREDICTIONS (Mean ± SD across MC iterations)\n")
                f.write("=" * 70 + "\n\n")
                for idx in OUTCOME_LABELS:
                    name = OUTCOME_LABEL_NAMES[idx]
                    if valid.any():
                        m = outcome_probs_mean[valid, idx].mean()
                        s = outcome_probs_std[valid, idx].mean() if outcome_probs_std is not None else 0
                        f.write(f"  {name:12s} probability: {m:.4f} ± {s:.4f}\n")
                if stratify:
                    f.write(
                        "\nNote: ensemble prob means are over all rows; interpret 4-class names only on mechanism-branch assays.\n"
                    )
                f.write("\n")
            if stratify:
                f.write(
                    "BRANCH-CONDITIONED (by assay Mode). Primary metrics: ``mech3_f1_macro`` / ``mech3_acc`` (section 1a); "
                    "``nonmech2_f1`` / ``nonmech2_acc`` (section 1b).\n\n"
                )
                vm = (
                    (outcome_true >= 0) & (outcome_true <= 3)
                    & (br_full == 1)
                    & (outcome_pred >= 0) & (outcome_pred <= 3)
                )
                if vm.sum() > 0:
                    if branch_mech_head_three_class:
                        f.write(
                            "1a) MECHANISM BRANCH — 3-class head vs flat reference (inactive, agonist, antagonist)\n"
                        )
                        f.write(
                            "    Flat reference can be 0–3; the mechanism head has no cytotoxic logit — "
                            "mapped preds on mech rows are 0–2 only.\n"
                        )
                        f.write("-" * 70 + "\n\n")
                        n_cyto_true = int(((outcome_true == 3) & vm).sum())
                        vm3 = vm & (outcome_true <= 2) & (outcome_pred <= 2)
                        if vm3.sum() > 0:
                            otm, opm = outcome_true[vm3], outcome_pred[vm3]
                            labels_3 = [0, 1, 2]
                            names_3 = [OUTCOME_LABEL_NAMES[i] for i in labels_3]
                            report_m, _ = support_aware_multiclass_report(
                                otm,
                                opm,
                                candidate_labels=labels_3,
                                target_names=names_3,
                                digits=4,
                            )
                            f.write(report_m)
                            cm_m = confusion_matrix(otm, opm, labels=labels_3)
                            f.write("\nCONFUSION MATRIX (rows=true, cols=pred):\n")
                            f.write("-" * 70 + "\n")
                            f.write(f"{'':12s} " + " ".join(f"{n:>12s}" for n in names_3) + "\n")
                            for i, row in enumerate(cm_m):
                                f.write(
                                    f"{names_3[i]:12s} "
                                    + " ".join(f"{val:12d}" for val in row) + "\n"
                                )
                            f.write("\n")
                        else:
                            f.write(
                                "(no mechanism-branch rows with flat truth in {0,1,2} and pred in {0,1,2} for 3×3 table)\n\n"
                            )
                        if n_cyto_true > 0:
                            f.write(
                                f"True cytotoxic (flat label 3) on mechanism rows: n={n_cyto_true:,} "
                                "(not predicted by 3-class head; excluded from table above).\n\n"
                            )
                    else:
                        f.write(
                            "1a) MECHANISM BRANCH — 4-class outcome (reference labels 0–3: inactive, agonist, antagonist, cytotoxic)\n"
                        )
                        f.write("-" * 70 + "\n\n")
                        otm, opm = outcome_true[vm], outcome_pred[vm]
                        report_m, _ = support_aware_multiclass_report(
                            otm,
                            opm,
                            candidate_labels=OUTCOME_LABELS,
                            target_names=target_names,
                            digits=4,
                        )
                        f.write(report_m)
                        cm_m = confusion_matrix(otm, opm, labels=OUTCOME_LABELS)
                        f.write("\nCONFUSION MATRIX (rows=true, cols=pred):\n")
                        f.write("-" * 70 + "\n")
                        f.write(f"{'':12s} " + " ".join(f"{OUTCOME_LABEL_NAMES[i]:>12s}" for i in OUTCOME_LABELS) + "\n")
                        for i, row in enumerate(cm_m):
                            f.write(
                                f"{OUTCOME_LABEL_NAMES[OUTCOME_LABELS[i]]:12s} "
                                + " ".join(f"{val:12d}" for val in row) + "\n"
                            )
                        f.write("\n")
                if (
                    nm_arr is not None
                    and nm_true_arr is not None
                    and len(nm_arr) == len(outcome_true)
                    and len(nm_true_arr) == len(outcome_true)
                ):
                    vn_nm = (
                        (br_full == 0)
                        & (nm_true_arr >= 0) & (nm_true_arr <= 1)
                        & (nm_arr >= 0) & (nm_arr <= 1)
                    )
                    if vn_nm.sum() > 0:
                        f.write(
                            "1b) NON-MECHANISM BRANCH — 2-class outcome (head/truth: 0=active, 1=inactive; truth from CC2-derived nonmech2_label)\n"
                        )
                        f.write("-" * 70 + "\n\n")
                        yt_b = (nm_true_arr[vn_nm] == _BR_NONMECH_ACTIVE).astype(int)
                        yp_b = (nm_arr[vn_nm] == 0).astype(int)
                        f.write(
                            classification_report(
                                yt_b, yp_b, labels=[0, 1], target_names=["inactive", "active"],
                                digits=4, zero_division=0
                            )
                        )
                        cm_b = confusion_matrix(yt_b, yp_b, labels=[0, 1])
                        f.write("\nCONFUSION MATRIX (rows=true, cols=pred):\n")
                        f.write("-" * 70 + "\n")
                        f.write(f"{'':12s} {'inactive':>12s} {'active':>12s}\n")
                        for i, name in enumerate(["inactive", "active"]):
                            f.write(f"{name:12s} {cm_b[i, 0]:12d} {cm_b[i, 1]:12d}\n")
                        f.write("\n")
                else:
                    vn = (
                        (outcome_true >= 0) & (outcome_true <= 3)
                        & (br_full == 0)
                        & (outcome_pred >= 0) & (outcome_pred <= 1)
                    )
                    if vn.sum() > 0:
                        f.write(
                            "1b) NON-MECHANISM BRANCH — 2-class (legacy: outcome_pred 0–1 on non-mech rows)\n"
                        )
                        f.write("-" * 70 + "\n\n")
                        yt_b = (outcome_true[vn] >= 1).astype(int)
                        yp_b = (outcome_pred[vn] >= 1).astype(int)
                        f.write(
                            classification_report(
                                yt_b, yp_b, labels=[0, 1], target_names=["inactive", "active"],
                                digits=4, zero_division=0
                            )
                        )
                        cm_b = confusion_matrix(yt_b, yp_b, labels=[0, 1])
                        f.write("\nCONFUSION MATRIX (rows=true, cols=pred):\n")
                        f.write("-" * 70 + "\n")
                        f.write(f"{'':12s} {'inactive':>12s} {'active':>12s}\n")
                        for i, name in enumerate(["inactive", "active"]):
                            f.write(f"{name:12s} {cm_b[i, 0]:12d} {cm_b[i, 1]:12d}\n")
                        f.write("\n")
            else:
                f.write("1) FLAT 4-CLASS OUTCOME (inactive, agonist, antagonist, cytotoxic)\n")
            if not stratify:
                f.write("-" * 70 + "\n\n")
                f.write("CLASSIFICATION METRICS:\n")
                f.write("-" * 70 + "\n\n")
            if mc_iteration_predictions is not None and iteration is None:
                from sklearn.metrics import precision_recall_fscore_support
                all_precisions = {l: [] for l in OUTCOME_LABELS}
                all_recalls = {l: [] for l in OUTCOME_LABELS}
                all_f1s = {l: [] for l in OUTCOME_LABELS}
                all_supports = {l: [] for l in OUTCOME_LABELS}
                for iter_data in mc_iteration_predictions:
                    ot = np.array(iter_data['outcome_true'])
                    op = np.array(iter_data['outcome_pred'])
                    v = (ot >= 0) & (ot <= 3) & (op >= 0) & (op <= 3)
                    if v.sum() > 0:
                        prec, rec, f1, sup = precision_recall_fscore_support(ot[v], op[v], labels=OUTCOME_LABELS, zero_division=0)
                        for idx, label in enumerate(OUTCOME_LABELS):
                            all_precisions[label].append(prec[idx])
                            all_recalls[label].append(rec[idx])
                            all_f1s[label].append(f1[idx])
                            all_supports[label].append(sup[idx])
                _iter_hdr = (
                    "Per-MC-iteration summary (mean ± SD; mechanism-branch 3-class head rows with valid preds):\n\n"
                    if stratify and branch_mech_head_three_class
                    else (
                        "Per-MC-iteration summary (mean ± SD; mechanism-branch 4-class rows with valid preds):\n\n"
                        if stratify
                        else "Classification report (mean ± SD across MC iterations):\n\n"
                    )
                )
                f.write(_iter_hdr)
                for label in OUTCOME_LABELS:
                    name = OUTCOME_LABEL_NAMES[label]
                    prec_m = np.mean(all_precisions[label]) if all_precisions[label] else np.nan
                    rec_m = np.mean(all_recalls[label]) if all_recalls[label] else np.nan
                    f1_m = np.mean(all_f1s[label]) if all_f1s[label] else np.nan
                    sup_m = int(np.mean(all_supports[label])) if all_supports[label] else 0
                    f.write(f"  {name:12s}  prec={prec_m:.4f}  rec={rec_m:.4f}  f1={f1_m:.4f}  support={sup_m}\n")
                f.write("\n")
            if not stratify:
                f.write(report)
                f.write("\n\nCONFUSION MATRIX (rows=true, cols=pred):\n")
                f.write("-" * 70 + "\n")
                f.write(f"{'':12s} " + " ".join(f"{OUTCOME_LABEL_NAMES[i]:>12s}" for i in OUTCOME_LABELS) + "\n")
                for i, row in enumerate(cm):
                    f.write(f"{OUTCOME_LABEL_NAMES[OUTCOME_LABELS[i]]:12s} " + " ".join(f"{val:12d}" for val in row) + "\n")
            # Legacy non-branch runs: optional extra blocks (binary activity + heads). Branch-conditioned
            # (stratify) reports already contain 1a/1b only — do not append ASSAY-POSITIVE / 3-class mech / duplicate non-mech.
            if (
                not stratify
                and branch_activity_true is not None
                and branch_activity_pred is not None
                and branch_mech_true is not None
                and branch_mech_pred is not None
            ):
                _append_branch_head_sections_to_file(
                    f,
                    branch_activity_true,
                    branch_activity_pred,
                    branch_mech_true,
                    branch_mech_pred,
                    branch_is_mech=branch_is_mech,
                    nonmech_true=branch_nonmech_true,
                    nonmech_pred=branch_nonmech_pred,
                )
    return {
        'mech3_acc': mech3_acc,
        'mech3_f1_macro': mech3_f1_macro,
        'nonmech2_acc': nonmech2_acc,
        'nonmech2_f1': nonmech2_f1,
        'final_acc': mech3_acc,
        'final_f1': mech3_f1_macro,
        'activity_acc': mech3_acc,
        'activity_f1': mech3_f1_macro,
        'mechanism_acc': np.nan,
        'mechanism_f1': np.nan,
    }


def generate_branch_classification_report(activity_true, activity_pred, 
                                                  mechanism_true, mechanism_pred,
                                                  split_name, save_dir, iteration=None,
                                                  activity_probs_mean=None, activity_probs_std=None,
                                                  mechanism_probs_mean=None, mechanism_probs_std=None,
                                                  mc_iteration_predictions=None):
    """Generate classification report for joint activity+mechanism outcome prediction (template format for ensemble)."""
    
    # Activity report
    valid_activity = activity_true != -1
    if valid_activity.any():
        act_true = activity_true[valid_activity]
        act_pred = activity_pred[valid_activity]
        
        activity_acc = accuracy_score(act_true, act_pred)
        activity_f1 = f1_score(act_true, act_pred, average='binary', zero_division=0)
    else:
        activity_acc = np.nan
        activity_f1 = np.nan
    
    # Mechanism report
    valid_mechanism = mechanism_true != -1
    if valid_mechanism.any():
        mech_true = mechanism_true[valid_mechanism]
        mech_pred = mechanism_pred[valid_mechanism]
        
        mechanism_acc = accuracy_score(mech_true, mech_pred)
        mechanism_f1 = support_aware_macro_f1(
            mech_true, mech_pred, sorted(set(np.asarray(mech_true).tolist()))
        )
    else:
        mechanism_acc = np.nan
        mechanism_f1 = np.nan
    
        # Final combined outcome (0=agonist, 1=antagonist, 2=cytotoxic, 4=inactive; -1=ignored)
    final_true, final_pred = to_final_labels(activity_true, activity_pred, mechanism_true, mechanism_pred)
    
    if len(final_true) > 0:
        final_true = np.array(final_true)
        final_pred = np.array(final_pred)
        valid = (final_true != -1) & (final_pred != -1)
        n_valid = valid.sum()
        if n_valid > 0:
            final_acc = accuracy_score(final_true[valid], final_pred[valid])
            final_f1 = support_aware_macro_f1(
                final_true[valid], final_pred[valid], [0, 1, 2, 4]
            )
        else:
            final_acc = np.nan
            final_f1 = np.nan
        
        # Save detailed report for first iteration or final aggregate
        if iteration == 0 or iteration is None:
            final_labels = {
                0: "agonist", 1: "antagonist", 2: "cytotoxic", 4: "inactive"
            }
            labels_final = [0, 1, 2, 4]
            final_target_names = [final_labels[i] for i in labels_final]
            use_true = final_true[valid] if n_valid > 0 else np.array([], dtype=final_true.dtype)
            use_pred = final_pred[valid] if n_valid > 0 else np.array([], dtype=final_pred.dtype)
            report, _ = support_aware_multiclass_report(
                use_true,
                use_pred,
                candidate_labels=labels_final,
                target_names=final_target_names,
                digits=4,
            )
            cm = confusion_matrix(use_true, use_pred, labels=labels_final) if n_valid > 0 else np.zeros((len(labels_final), len(labels_final)), dtype=int)
            
            suffix = f"_iter{iteration}" if iteration is not None else ""
            report_path = save_dir / f"{split_name}_outcome_report{suffix}.txt"
            
            with open(report_path, "w") as f:
                f.write(f"{split_name.upper()} JOINT ACTIVITY+MECHANISM OUTCOME CLASSIFICATION\n")
                f.write("=" * 70 + "\n\n")
                # Ensemble template: prediction confidence (mean ± SD)
                if activity_probs_mean is not None and iteration is None:
                    f.write("ENSEMBLE PREDICTIONS (Mean ± SD across MC iterations)\n")
                    f.write("=" * 70 + "\n\n")
                    f.write("PREDICTION CONFIDENCE (Mean ± SD of Probabilities):\n")
                    f.write("-" * 70 + "\n\n")
                    f.write("Activity Predictions:\n")
                    valid_act = activity_true != -1
                    if valid_act.any():
                        inactive_probs = activity_probs_mean[valid_act, 0]
                        active_probs = activity_probs_mean[valid_act, 1]
                        inactive_stds = activity_probs_std[valid_act, 0]
                        active_stds = activity_probs_std[valid_act, 1]
                        f.write(f"  Inactive probability: {inactive_probs.mean():.4f} ± {inactive_stds.mean():.4f}\n")
                        f.write(f"  Active probability:   {active_probs.mean():.4f} ± {active_stds.mean():.4f}\n")
                    f.write("\nMechanism Predictions (for active samples):\n")
                    valid_mech = (activity_true == 1)
                    if valid_mech.any():
                        mech_names = ["Agonist", "Antagonist", "Cytotoxic"]
                        for idx, name in enumerate(mech_names):
                            probs = mechanism_probs_mean[valid_mech, idx]
                            stds = mechanism_probs_std[valid_mech, idx]
                            f.write(f"  {name:15s} probability: {probs.mean():.4f} ± {stds.mean():.4f}\n")
                    f.write("\n" + "=" * 70 + "\n\n")
                f.write("CLASSIFICATION METRICS:\n")
                f.write("-" * 70 + "\n\n")
                # Mean ± SD across MC iterations (template)
                if mc_iteration_predictions is not None and iteration is None:
                    from sklearn.metrics import precision_recall_fscore_support
                    f.write("Classification report (mean ± SD across MC iterations):\n")
                    f.write("Precision, recall, f1-score, and support below are mean ± SD.\n\n")
                    all_precisions = {label: [] for label in labels_final}
                    all_recalls = {label: [] for label in labels_final}
                    all_f1s = {label: [] for label in labels_final}
                    all_supports = {label: [] for label in labels_final}
                    for iter_data in mc_iteration_predictions:
                        iter_final_true, iter_final_pred = to_final_labels(
                            iter_data['activity_true'], iter_data['activity_pred'],
                            iter_data['mechanism_true'], iter_data['mechanism_pred']
                        )
                        if len(iter_final_true) > 0:
                            iter_final_true = np.array(iter_final_true)
                            iter_final_pred = np.array(iter_final_pred)
                            prec, rec, f1, sup = precision_recall_fscore_support(
                                iter_final_true, iter_final_pred,
                                labels=labels_final,
                                zero_division=0
                            )
                            for idx, label in enumerate(labels_final):
                                all_precisions[label].append(prec[idx])
                                all_recalls[label].append(rec[idx])
                                all_f1s[label].append(f1[idx])
                                all_supports[label].append(sup[idx])
                    f.write(f"{'':15s} {'precision':>20s} {'recall':>20s} {'f1-score':>20s} {'support':>10s}\n")
                    f.write(f"{'-' * 90}\n")
                    for label in labels_final:
                        label_name = final_labels[label]
                        prec_mean = np.mean(all_precisions[label])
                        prec_std = np.std(all_precisions[label])
                        rec_mean = np.mean(all_recalls[label])
                        rec_std = np.std(all_recalls[label])
                        f1_mean = np.mean(all_f1s[label])
                        f1_std = np.std(all_f1s[label])
                        support = int(np.mean(all_supports[label]))
                        f.write(f"{label_name:15s} ")
                        f.write(f"{prec_mean:.4f}±{prec_std:.4f}".rjust(20) + " ")
                        f.write(f"{rec_mean:.4f}±{rec_std:.4f}".rjust(20) + " ")
                        f.write(f"{f1_mean:.4f}±{f1_std:.4f}".rjust(20) + " ")
                        f.write(f"{support:10d}\n")
                    total_support = sum([int(np.mean(all_supports[l])) for l in labels_final])
                    macro_prec = np.mean([np.mean(all_precisions[l]) for l in labels_final])
                    macro_prec_std = np.mean([np.std(all_precisions[l]) for l in labels_final])
                    macro_rec = np.mean([np.mean(all_recalls[l]) for l in labels_final])
                    macro_rec_std = np.mean([np.std(all_recalls[l]) for l in labels_final])
                    macro_f1 = np.mean([np.mean(all_f1s[l]) for l in labels_final])
                    macro_f1_std = np.mean([np.std(all_f1s[l]) for l in labels_final])
                    f.write(f"\n{'macro avg':15s} ")
                    f.write(f"{macro_prec:.4f}±{macro_prec_std:.4f}".rjust(20) + " ")
                    f.write(f"{macro_rec:.4f}±{macro_rec_std:.4f}".rjust(20) + " ")
                    f.write(f"{macro_f1:.4f}±{macro_f1_std:.4f}".rjust(20) + " ")
                    f.write(f"{total_support:10d}\n")
                    f.write("\nNote: SD represents variation across MC iterations\n")
                    f.write("\n" + "=" * 70 + "\n\n")
                    f.write("Ensemble (probability-averaged) single-point report (no SD):\n")
                    f.write("-" * 70 + "\n\n")
                f.write(report)
                f.write("\n\nCONFUSION MATRIX:\n")
                f.write("-" * 70 + "\n")
                f.write(f"{'':15s} " + " ".join(f"{final_labels[i]:>15s}" for i in labels_final) + "\n")
                for i, row in enumerate(cm):
                    label = final_labels[labels_final[i]]
                    f.write(f"{label:15s} " + " ".join(f"{val:15d}" for val in row) + "\n")
                # Per-class prediction uncertainty (template)
                if activity_probs_mean is not None and iteration is None:
                    f.write("\n" + "=" * 70 + "\n")
                    f.write("PER-CLASS PREDICTION UNCERTAINTY:\n")
                    f.write("-" * 70 + "\n\n")
                    for class_idx in labels_final:
                        class_name = final_labels[class_idx]
                        original_indices = []
                        for i in range(len(activity_true)):
                            if get_final_label_true(activity_true[i], mechanism_true[i]) == -1:
                                continue
                            pred_label = 4 if activity_pred[i] == 0 else (-1 if mechanism_pred[i] == -1 else mechanism_pred[i])
                            if pred_label == class_idx:
                                original_indices.append(i)
                        if len(original_indices) > 0:
                            f.write(f"{class_name.upper()} (n={len(original_indices)}):\n")
                            orig_idx = np.array(original_indices)
                            act_prob_mean = activity_probs_mean[orig_idx].mean(axis=0)
                            act_prob_std = activity_probs_std[orig_idx].mean(axis=0)
                            f.write(f"  Activity: inactive={act_prob_mean[0]:.4f}±{act_prob_std[0]:.4f}, ")
                            f.write(f"active={act_prob_mean[1]:.4f}±{act_prob_std[1]:.4f}\n")
                            if class_idx != 4:
                                mech_prob_mean = mechanism_probs_mean[orig_idx].mean(axis=0)
                                mech_prob_std = mechanism_probs_std[orig_idx].mean(axis=0)
                                f.write(f"  Mechanism: agonist={mech_prob_mean[0]:.4f}±{mech_prob_std[0]:.4f}, ")
                                f.write(f"antagonist={mech_prob_mean[1]:.4f}±{mech_prob_std[1]:.4f}, ")
                                f.write(f"cytotoxic={mech_prob_mean[2]:.4f}±{mech_prob_std[2]:.4f}, ")
                                f.write(f"inactive={mech_prob_mean[3]:.4f}±{mech_prob_std[3]:.4f}\n")
                            f.write("\n")
    else:
        final_acc = np.nan
        final_f1 = np.nan
    
    return {
        'activity_acc': activity_acc,
        'activity_f1': activity_f1,
        'mechanism_acc': mechanism_acc,
        'mechanism_f1': mechanism_f1,
        'final_acc': final_acc,
        'final_f1': final_f1,
    }


def main(teacher_type=None):
    """Main training and evaluation pipeline with Monte Carlo joint training.
    If teacher_type is provided (e.g. from main_mc), apply it first so RESULT_DIR is correct for cls/mean/fusion/none."""
    if teacher_type is not None:
        apply_teacher_type(teacher_type)
    # Per-rank seed when DDP so each GPU gets a different shuffle (same as bi_ema).
    set_seed(
        ProtocolConfig.SEED + getattr(ProtocolConfig, "LOCAL_RANK", 0),
        deterministic_cuda=getattr(ProtocolConfig, "DETERMINISTIC_CUDA", True),
    )
    ProtocolConfig.RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # Setup logging: only rank 0 logs (DDP-safe). Non-zero ranks set to CRITICAL so no duplicate lines.
    _is_main = _is_main_process()
    _handlers = [logging.StreamHandler()]
    if _is_main:
        _handlers.insert(0, logging.FileHandler(ProtocolConfig.RESULT_DIR / "train_mc_joint.log"))
    logging.basicConfig(
        level=logging.INFO if _is_main else logging.CRITICAL,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=_handlers,
        force=True
    )
    logging.info(f"result dir:                 {ProtocolConfig.RESULT_DIR}")
    logging.info(f"chemberta distillation:     {ProtocolConfig.FREEZE_CHEMBERTA_DISTILL}")
    logging.info(f"chemberta outcome:          {ProtocolConfig.FREEZE_CHEMBERTA_OUTCOME}")
    logging.info(f"chemberta unfreeze top N:   {getattr(ProtocolConfig, 'CHEMBERTA_UNFREEZE_TOP_N', 0)}")
    logging.info(f"use random chemberta:       {getattr(ProtocolConfig, 'USE_RANDOM_CHEMBERTA', False)}")
    logging.info(f"shuffle dr/protocol:        {getattr(ProtocolConfig, 'USE_SHUFFLE_DR_PROTOCOL', False)}")
    logging.info(f"cls dimension:              {ProtocolConfig.CLS_DIM}")
    logging.info(f"hidden dimension:           {ProtocolConfig.HIDDEN_DIM}")
    logging.info(f"dropout:                    {ProtocolConfig.DROPOUT}")
    logging.info(f"Phase 1 distill loss:       {getattr(ProtocolConfig, 'PHASE1_DISTILL_LOSS', 'cosine_plus_mse')} (mse_alpha={getattr(ProtocolConfig, 'PHASE1_DISTILL_MSE_ALPHA', 1.0)})")
    logging.info(f"emphasis factor:            {getattr(ProtocolConfig, 'EMPHASIS_FACTOR', 1.0)}")
    logging.info(f"AC50 loss weight:           {getattr(ProtocolConfig, 'AC50_LOSS_WEIGHT', 1.0)}")
    logging.info(f"batch size (Phase 1 distil):{ProtocolConfig.BATCH_SIZE}")
    logging.info(f"batch size (Phase 2 outcome):{getattr(ProtocolConfig, 'BATCH_SIZE_OUTCOME', ProtocolConfig.BATCH_SIZE)}")
    logging.info(f"learning rate:              {ProtocolConfig.LEARNING_RATE}")
    logging.info(f"weight decay size:          {ProtocolConfig.WEIGHT_DECAY}")
    logging.info(f"max epochs (Phase 1 distill:{ProtocolConfig.MAX_EPOCHS_DISTILL}")
    logging.info(f"max epochs (Phase 2 outcome):{ProtocolConfig.MAX_EPOCHS_OUTCOME}")
    logging.info(f"patience:                   {ProtocolConfig.PATIENCE}")
    logging.info(f"val subset (early stop):    {getattr(ProtocolConfig, 'VAL_SUBSET_FRACTION', 1.0)}")
    if _is_main:
        log_core_knobs(ProtocolConfig)

    logging.info("=" * 70)
    logging.info("FLAT 4-CLASS OUTCOME + AC50 WITH MONTE CARLO (bi_ema-aligned data)")
    logging.info("=" * 70)
    logging.info(f"Device: {ProtocolConfig.DEVICE}")
    if ProtocolConfig.N_MC_ITERATIONS == 1:
        logging.info("Note: N_MC_ITERATIONS=1; some metrics (e.g. correlation in constant groups) may be NA.")
    logging.info("Loss: L = L_outcome (4-class) + AC50_LOSS_WEIGHT * L_ac50")
    logging.info(f"Balanced sampling: {ProtocolConfig.INACTIVE_RATIO}:1 (inactive:active)")
    
    # Load data (already QC'd and restricted to allowed Curve_class2 inside load_and_prepare_data)
    teacher_cls_df = load_protocol_cls_teacher()
    train_df, val_df, test_df, full_df, _dropped_cc2_curves = load_and_prepare_data(teacher_cls_df)
    
    # Aggregate curves (only replicates with Curve_class2 in allowed set; aligns with teacher and outcome losses)
    logging.info('\nAggregating curve data (allowed Curve_class2 only)...')
    # Log curve-level outcome counts (per replicate) for train so we can compare with post-aggregation
    if "outcome_collapsed" in train_df.columns:
        train_curve_counts = train_df["outcome_collapsed"].value_counts().sort_index()
        logging.info("Train curve-level outcome counts (before aggregation, one row per replicate):")
        for label, count in train_curve_counts.items():
            logging.info(f"  {label}: {count:,}")
        logging.info(f"  Total train curves: {len(train_df):,}")
    train_df_curve = aggregate_curves_allowed_cc2(train_df)
    val_df_curve = aggregate_curves_allowed_cc2(val_df)
    test_df_curve = aggregate_curves_allowed_cc2(test_df)
    logging.info(f"Aggregated: train={len(train_df_curve):,}, val={len(val_df_curve):,}, test={len(test_df_curve):,} rows (one per chemical × protocol)")
    
    # Flat 4-class labels (inconclusive → unknown → -1, ignored in loss)
    train_df_curve = prepare_flat_outcome_labels(train_df_curve)
    val_df_curve = prepare_flat_outcome_labels(val_df_curve)
    test_df_curve = prepare_flat_outcome_labels(test_df_curve)
    
    # Protocol mapping
    protocol_names = sorted(teacher_cls_df['Protocol_name'].unique())
    protocol_to_idx = {name: idx for idx, name in enumerate(protocol_names)}
    logging.info(f"\nNumber of protocols: {len(protocol_names)}")
    
    # Create validation and test loaders (full sets)
    val_ds = ProtocolSpecificDataset(val_df_curve, teacher_cls_df, protocol_to_idx)
    test_ds = ProtocolSpecificDataset(test_df_curve, teacher_cls_df, protocol_to_idx)
    
    val_loader = DataLoader(
        val_ds, batch_size=ProtocolConfig.BATCH_SIZE, shuffle=False,
        collate_fn=collate_fn, num_workers=ProtocolConfig.NUM_WORKERS,
        pin_memory=ProtocolConfig.PIN_MEMORY
    )
    # Random subset of validation set for early-stopping (faster; full val used for final eval each MC iter)
    val_subset_frac = getattr(ProtocolConfig, "VAL_SUBSET_FRACTION", 1.0)
    val_subset_frac = max(0.01, min(1.0, float(val_subset_frac)))
    n_val = len(val_ds)
    n_early = max(1, int(n_val * val_subset_frac))
    rng_val = np.random.default_rng(ProtocolConfig.SEED)
    val_early_indices = rng_val.choice(n_val, size=n_early, replace=False).tolist()
    val_ds_early = Subset(val_ds, val_early_indices)
    val_loader_early = DataLoader(
        val_ds_early, batch_size=ProtocolConfig.BATCH_SIZE, shuffle=False,
        collate_fn=collate_fn, num_workers=ProtocolConfig.NUM_WORKERS,
        pin_memory=ProtocolConfig.PIN_MEMORY
    )
    logging.info(f"Early-stopping validation: {n_early:,} / {n_val:,} samples ({100 * val_subset_frac:.0f}%)")
    test_loader = DataLoader(
        test_ds, batch_size=ProtocolConfig.BATCH_SIZE, shuffle=False,
        collate_fn=collate_fn, num_workers=ProtocolConfig.NUM_WORKERS,
        pin_memory=ProtocolConfig.PIN_MEMORY
    )
    
    # Monte Carlo Training Loop
    logging.info("\n" + "=" * 70)
    logging.info("MONTE CARLO JOINT TRAINING")
    logging.info("=" * 70)
    
    # Storage for predictions across MC iterations
    val_predictions = defaultdict(lambda: {
        'outcome_preds': [],
        'outcome_probs': [],
    })
    test_predictions = defaultdict(lambda: {
        'outcome_preds': [],
        'outcome_probs': [],
    })
    
    mc_metrics = {
        'val': [],
        'test': []
    }
    
    # Storage for per-protocol and per-chemical results
    mc_protocol_results = {
        'val': [],
        'test': []
    }
    mc_chemical_results = {
        'val': [],
        'test': []
    }
    mc_iteration_predictions = {
        'val': [],
        'test': []
    }
    
    # Teacher architecture dims (fresh teacher + EMA created each mc_iter for independence)
    dr_dim = None
    chem_dim = None
    if "dr_tokens" in teacher_cls_df.columns:
        dr_dims = []
        for i in range(min(10, len(teacher_cls_df))):
            arr = np.asarray(teacher_cls_df["dr_tokens"].iloc[i])
            if arr.ndim >= 2:
                dr_dims.append(arr.shape[-1])
            elif arr.ndim == 1:
                dr_dims.append(arr.shape[0])
        dr_dim = int(np.median(dr_dims)) if dr_dims else 768
        chem_dim = from_pretrained_local(AutoConfig.from_pretrained, ProtocolConfig.CHEM_MODEL_NAME).hidden_size
        teacher_type = getattr(ProtocolConfig, "TEACHER_TYPE", "bi")
        teacher_label = {
            "bi": "BidirectionalCrossAttnTeacher(C_tokens×D_tokens) → cls_dim (cached; random init, not from backbone ckpt)",
            "fusion": "FusionTeacher self-attn over [C;D] tokens → cls_dim (cached)",
            "mean": "concat(mean(C), mean(D)) pooled only → cls_dim (cached)",
            "cls": "Precomputed CLS only (no trainable teacher)",
            "none": "No teacher (ablation)",
        }.get(teacher_type, "Teacher")
        logging.info(f"{teacher_label} (chem_dim={chem_dim}, dr_dim={dr_dim}); teacher embedding cache built on 100% data.")
    else:
        logging.info("Using assay CLS as teacher (no dr_tokens in pkl)")

    # Shared tokenizer and ChemBERTa (reused across MC iters; ChemBERTa reset each iter for MC independence)
    logging.info("\nLoading shared tokenizer and ChemBERTa (once for all MC iterations)...")
    shared_tokenizer, shared_chemberta = load_chemberta_pair(ProtocolConfig.CHEM_MODEL_NAME)
    initial_chemberta_state = {k: v.cpu().clone() for k, v in shared_chemberta.state_dict().items()}

    # Precompute ChemBERTa embedding cache once for all chemicals (outside mc_iter). Disable when using random encoder.
    use_random_chemberta = getattr(ProtocolConfig, "USE_RANDOM_CHEMBERTA", False)
    use_cache = (
        not use_random_chemberta
        and (
            ProtocolConfig.FREEZE_CHEMBERTA_DISTILL
            or getattr(ProtocolConfig, "FREEZE_CHEMBERTA_OUTCOME", False)
        )
    )

    # Store ground truth labels (first MC iter)
    val_outcome_true_saved = None
    val_smiles_saved = None
    val_protocols_saved = None
    test_outcome_true_saved = None
    test_smiles_saved = None
    test_protocols_saved = None

    # Load and filter external test set (once before MC loop)
    logging.info("\nLoading external test set...")
    external_df_filtered, _ = load_and_filter_external(ProtocolConfig)
    if external_df_filtered is not None:
        n_chem_e = len(external_df_filtered)
        n_proto_e = len(protocol_names)
        external_running_mean = np.zeros((n_chem_e, n_proto_e, 4), dtype=np.float64)
        external_running_M2 = np.zeros((n_chem_e, n_proto_e, 4), dtype=np.float64)
        external_running_mean_ac50 = np.zeros((n_chem_e, n_proto_e), dtype=np.float64)
        external_running_M2_ac50 = np.zeros((n_chem_e, n_proto_e), dtype=np.float64)
        n_external_iters = 0
        logging.info(f"  External: {n_chem_e:,} chemicals × {n_proto_e} protocols (predictions each MC iter)")
    else:
        external_running_mean = external_running_M2 = None
        external_running_mean_ac50 = external_running_M2_ac50 = None
        n_external_iters = 0

    # Build h_chem_cache once (initial ChemBERTa); reused for all MC iters (cache valid whenever ChemBERTa is frozen).
    # Tokenization and ChemBERTa forward run only here — not inside mc_iter or training loops — so the bottleneck is moved out.
    unique_smiles_cache = None
    h_chem_cache = None
    if use_cache:
        unique_smiles_cache = (
            set(train_df_curve["SMILES"].astype(str).str.strip())
            | set(val_ds.df["SMILES"].astype(str).str.strip())
            | set(test_ds.df["SMILES"].astype(str).str.strip())
        )
        if external_df_filtered is not None:
            unique_smiles_cache |= set(external_df_filtered["SMILES"].astype(str).str.strip())
        logging.info(
            f"Building ChemBERTa cache once for {len(unique_smiles_cache):,} unique SMILES "
            f"(tokenization + ChemBERTa outside MC loop; no tokenizer in training)"
        )
        h_chem_cache = compute_chem_embedding_cache(
            shared_chemberta, shared_tokenizer, list(unique_smiles_cache), ProtocolConfig.DEVICE
        )

    if h_chem_cache is not None:
        setup_trained_teacher_caches_for_branch(
            train_df,
            val_df,
            test_df,
            teacher_cls_df,
            h_chem_cache,
            chem_dim=chem_dim,
            dr_dim=dr_dim,
        )
        if _is_main_process() and ProtocolConfig.TEACHER_EMBEDDING_CACHE is not None:
            logging.info(
                "  DR teacher cache: %s (smiles, protocol) pairs (type=%s)",
                f"{len(ProtocolConfig.TEACHER_EMBEDDING_CACHE):,}",
                getattr(ProtocolConfig, "TEACHER_TYPE", "bi"),
            )

    for mc_iter in range(ProtocolConfig.N_MC_ITERATIONS):
        logging.info(f"\n{'=' * 70}")
        logging.info(f"MONTE CARLO ITERATION {mc_iter + 1}/{ProtocolConfig.N_MC_ITERATIONS}")
        logging.info(f"{'=' * 70}")
        set_seed(
            ProtocolConfig.SEED + mc_iter,
            deterministic_cuda=getattr(ProtocolConfig, "DETERMINISTIC_CUDA", True),
        )

        # Create balanced sample
        seed = ProtocolConfig.SEED + mc_iter
        balanced_train_df_curve = create_balanced_dataset(train_df_curve, seed, ProtocolConfig.INACTIVE_RATIO)
        
        # CREATE THE DATASET HERE (inside MC loop, after balanced sampling)
        balanced_train_ds = ProtocolSpecificDataset(balanced_train_df_curve, teacher_cls_df, protocol_to_idx)
        
        # CE class weights (4-class): sqrt-inverse frequency, then ×EMPHASIS_FACTOR on classes 1–3 (see config.EMPHASIS_FACTOR)
        outcome_class_weights = compute_outcome_class_weights(
            balanced_train_df_curve,
            emphasis_active=getattr(ProtocolConfig, "EMPHASIS_FACTOR", 1.0),
            max_weight=10.0,
        )
        
        # Teacher embeddings are from cache (built once on 100% data); no trainable teacher module per iter.
        teacher_type = getattr(ProtocolConfig, "TEACHER_TYPE", "bi")
        teacher_module = None
        teacher_ema = None

        # Reset ChemBERTa to initial state for MC independence (cache already built once, reused)
        shared_chemberta.load_state_dict(initial_chemberta_state)
        use_cls_concat = (teacher_type == "cls")
        model = ProtocolSpecificStudentModel(
            chem_model_name=ProtocolConfig.CHEM_MODEL_NAME,
            num_protocols=len(protocol_names),
            cls_dim=ProtocolConfig.CLS_DIM,
            hidden_dim=ProtocolConfig.HIDDEN_DIM,
            dropout=ProtocolConfig.DROPOUT,
            freeze_chemberta=ProtocolConfig.FREEZE_CHEMBERTA_DISTILL,
            unfreeze_top_n=getattr(ProtocolConfig, 'CHEMBERTA_UNFREEZE_TOP_N', 0),
            use_cls_concat_teacher=use_cls_concat,
            # tokenizer=shared_tokenizer,
            # chemberta=shared_chemberta,
        ).to(ProtocolConfig.DEVICE)
        if use_random_chemberta:
            destroy_chemberta(model)
            reset_and_freeze_protocol_embedding(model)
        if getattr(ProtocolConfig, "DDP", False):
            import torch.distributed as dist
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[ProtocolConfig.LOCAL_RANK])
        _model_module = model.module if hasattr(model, 'module') else model
        # Phase 1: Pure distillation (teacher → student). Transfer dose-response knowledge. Skip for "none".
        if teacher_type != "none":
            logging.info("\n  Phase 1: Pure distillation (teacher → student)")
            _model_module.set_chemberta_freeze(ProtocolConfig.FREEZE_CHEMBERTA_DISTILL)
            best_phase1_loss = train_student_distillation_mc(
                balanced_train_ds, val_loader_early, model, ProtocolConfig,
                protocol_to_idx, teacher_cls_df, mc_iter,
                teacher_module=teacher_module,
                teacher_ema=teacher_ema,
                h_chem_cache=None if use_random_chemberta else h_chem_cache,
            )
            logging.info(f"  Phase 1 complete: best_val_mse={best_phase1_loss:.4f}")
        else:
            logging.info("\n  Phase 1 (Pure distillation): Skipped (no teacher); Phase 2 only.")
            _model_module.set_chemberta_freeze(ProtocolConfig.FREEZE_CHEMBERTA_OUTCOME)
        
        # Phase 2: Outcome prediction — map learned representations to outcomes (activity, mechanism, AC50).
        logging.info(f"\n  Phase 2: Outcome prediction (student learns task)")
        _model_module.set_chemberta_freeze(ProtocolConfig.FREEZE_CHEMBERTA_OUTCOME)
        best_outcome_loss = train_joint_outcome_prediction(
            balanced_train_ds, val_loader_early, model, ProtocolConfig,
            outcome_class_weights,
            protocol_to_idx, teacher_cls_df, mc_iter,
            h_chem_cache=None if use_random_chemberta else (h_chem_cache if use_cache else None),
        )
        logging.info(f"  Phase 2 complete: best_val_loss={best_outcome_loss:.4f}")
    
        # Evaluate on validation/test and record metrics (rank 0 only in DDP)
        if _is_main_process():
            (val_outcome_true, val_outcome_pred, val_outcome_probs,
             val_smiles, val_protocols, val_ac50_pred, val_ac50_obs) = \
                evaluate_outcome_model(model, val_loader, ProtocolConfig, 'val', h_chem_cache=None if use_random_chemberta else (h_chem_cache if ProtocolConfig.FREEZE_CHEMBERTA_OUTCOME else None))

            if mc_iter == 0:
                val_outcome_true_saved = val_outcome_true
                val_smiles_saved = val_smiles
                val_protocols_saved = val_protocols

            val_metrics = generate_outcome_classification_report(
                val_outcome_true, val_outcome_pred,
                'val', ProtocolConfig.RESULT_DIR, iteration=mc_iter
            )
            mc_metrics['val'].append(val_metrics)
            mc_iteration_predictions['val'].append({
                'outcome_true': np.asarray(val_outcome_true),
                'outcome_pred': np.asarray(val_outcome_pred),
                'outcome_probs': np.asarray(val_outcome_probs),
                'ac50_pred': np.asarray(val_ac50_pred),
            })

            val_protocol_metrics = compute_per_group_metrics(
                val_outcome_true, val_outcome_pred,
                val_protocols, 'protocol',
                ac50_obs=val_ac50_obs, ac50_pred=val_ac50_pred,
            )
            mc_protocol_results['val'].append(val_protocol_metrics)

            val_chemical_metrics = compute_per_group_metrics(
                val_outcome_true, val_outcome_pred,
                val_smiles, 'chemical',
                ac50_obs=val_ac50_obs, ac50_pred=val_ac50_pred,
            )
            mc_chemical_results['val'].append(val_chemical_metrics)

            (test_outcome_true, test_outcome_pred, test_outcome_probs,
             test_smiles, test_protocols, test_ac50_pred, test_ac50_obs) = \
                evaluate_outcome_model(model, test_loader, ProtocolConfig, 'test', h_chem_cache=None if use_random_chemberta else (h_chem_cache if ProtocolConfig.FREEZE_CHEMBERTA_OUTCOME else None))

            if mc_iter == 0:
                test_outcome_true_saved = test_outcome_true
                test_smiles_saved = test_smiles
                test_protocols_saved = test_protocols

            test_metrics = generate_outcome_classification_report(
                test_outcome_true, test_outcome_pred,
                'test', ProtocolConfig.RESULT_DIR, iteration=mc_iter
            )
            mc_metrics['test'].append(test_metrics)
            mc_iteration_predictions['test'].append({
                'outcome_true': np.asarray(test_outcome_true),
                'outcome_pred': np.asarray(test_outcome_pred),
                'outcome_probs': np.asarray(test_outcome_probs),
                'ac50_pred': np.asarray(test_ac50_pred),
            })

            test_protocol_metrics = compute_per_group_metrics(
                test_outcome_true, test_outcome_pred,
                test_protocols, 'protocol',
                ac50_obs=test_ac50_obs, ac50_pred=test_ac50_pred,
            )
            mc_protocol_results['test'].append(test_protocol_metrics)

            test_chemical_metrics = compute_per_group_metrics(
                test_outcome_true, test_outcome_pred,
                test_smiles, 'chemical',
                ac50_obs=test_ac50_obs, ac50_pred=test_ac50_pred,
            )
            mc_chemical_results['test'].append(test_chemical_metrics)

            logging.info(
                f"  Val:  mech3_acc={val_metrics['mech3_acc']:.4f}, mech3_f1_macro={val_metrics['mech3_f1_macro']:.4f}"
            )
            logging.info(
                f"  Test: mech3_acc={test_metrics['mech3_acc']:.4f}, mech3_f1_macro={test_metrics['mech3_f1_macro']:.4f}"
            )

            for i in range(len(val_outcome_pred)):
                val_predictions[i]['outcome_preds'].append(val_outcome_pred[i])
                val_predictions[i]['outcome_probs'].append(val_outcome_probs[i])

            for i in range(len(test_outcome_pred)):
                test_predictions[i]['outcome_preds'].append(test_outcome_pred[i])
                test_predictions[i]['outcome_probs'].append(test_outcome_probs[i])

    # Aggregate results (rank 0 only in DDP; other ranks have empty mc_metrics)
    if _is_main_process():
        logging.info("\n" + "=" * 70)
        logging.info("MONTE CARLO AGGREGATED RESULTS (Mean ± SD)")
        logging.info("=" * 70)

        for split_name, metrics_list in [('Validation', mc_metrics['val']), ('Test', mc_metrics['test'])]:
            logging.info(f"\n{split_name} Set (n={len(metrics_list)} iterations):")
            if len(metrics_list) == 0:
                logging.info("  (no iterations)")
                continue
            metrics_df = pd.DataFrame(metrics_list)
            logging.info(f"  Mech3 accuracy:  {metrics_df['mech3_acc'].mean():.4f} ± {metrics_df['mech3_acc'].std():.4f}")
            logging.info(f"  Mech3 macro F1:    {metrics_df['mech3_f1_macro'].mean():.4f} ± {metrics_df['mech3_f1_macro'].std():.4f}")
            summary_path = ProtocolConfig.RESULT_DIR / f"{split_name.lower()}_mc_summary.csv"
            summary_stats = pd.DataFrame({
                'Metric': ['mech3_acc', 'mech3_f1_macro'],
                'Mean': [metrics_df[m].mean() for m in ['mech3_acc', 'mech3_f1_macro']],
                'Std': [metrics_df[m].std() for m in ['mech3_acc', 'mech3_f1_macro']],
                'Min': [metrics_df[m].min() for m in ['mech3_acc', 'mech3_f1_macro']],
                'Max': [metrics_df[m].max() for m in ['mech3_acc', 'mech3_f1_macro']],
            })
            summary_stats.to_csv(summary_path, index=False, float_format='%.4f')
            metrics_df.to_csv(ProtocolConfig.RESULT_DIR / f"{split_name.lower()}_mc_all_iterations.csv",
                             index=False, float_format='%.4f')

        # Aggregate and save per-protocol results
        logging.info("\n" + "=" * 70)
        logging.info("PER-PROTOCOL RESULTS (Mean ± SD Across MC Iterations)")
        logging.info("=" * 70)
        for split_name, protocol_results in [('validation', mc_protocol_results['val']),
                                              ('test', mc_protocol_results['test'])]:
            logging.info(f"\n{split_name.title()} Set - Per-Protocol Metrics:")
            protocol_summary = aggregate_mc_group_metrics(protocol_results, 'protocol')
            protocol_summary = protocol_summary.sort_values('protocol')
            top_protocols = protocol_summary.nlargest(10, 'n_samples_mean')
            logging.info(f"\nTop 10 Protocols by Sample Count:")
            for _, row in top_protocols.iterrows():
                logging.info(
                    f"  {row['protocol']:40s}: "
                    f"n={row['n_samples_mean']:6.1f}, "
                    f"mech3_acc={row['mech3_acc_mean']:.4f}±{row['mech3_acc_std']:.4f}, "
                    f"mech3_f1_macro={row['mech3_f1_macro_mean']:.4f}±{row['mech3_f1_macro_std']:.4f}"
                )
            protocol_summary.to_csv(
                ProtocolConfig.RESULT_DIR / f"{split_name}_per_protocol_summary.csv",
                index=False, float_format='%.4f'
            )
            logging.info(f"\nSaved: {split_name}_per_protocol_summary.csv ({len(protocol_summary)} protocols)")

        # Aggregate and save per-chemical results
        logging.info("\n" + "=" * 70)
        logging.info("PER-CHEMICAL RESULTS (Mean ± SD Across MC Iterations)")
        logging.info("=" * 70)
        for split_name, chemical_results in [('validation', mc_chemical_results['val']),
                                              ('test', mc_chemical_results['test'])]:
            logging.info(f"\n{split_name.title()} Set - Per-Chemical Metrics:")
            chemical_summary = aggregate_mc_group_metrics(chemical_results, 'chemical')
            logging.info(f"  Total unique chemicals: {len(chemical_summary)}")
            logging.info(f"  Mean samples per chemical: {chemical_summary['n_samples_mean'].mean():.1f}")
            logging.info(f"  Mech3 accuracy (across all chemicals): {chemical_summary['mech3_acc_mean'].mean():.4f} ± {chemical_summary['mech3_acc_mean'].std():.4f}")
            logging.info(f"  Mech3 macro F1 (across all chemicals): {chemical_summary['mech3_f1_macro_mean'].mean():.4f} ± {chemical_summary['mech3_f1_macro_mean'].std():.4f}")
            multi_assay = chemical_summary[chemical_summary['n_samples_mean'] >= 5].sort_values('n_samples_mean', ascending=False)
            if len(multi_assay) > 0:
                logging.info(f"\n  Chemicals with ≥5 assays (showing top 10):")
                for idx, (_, row) in enumerate(multi_assay.head(10).iterrows()):
                    smiles_short = row['chemical'][:50] + '...' if len(row['chemical']) > 50 else row['chemical']
                    logging.info(
                        f"    {idx+1:2d}. n={row['n_samples_mean']:6.1f}, "
                        f"mech3_acc={row['mech3_acc_mean']:.4f}±{row['mech3_acc_std']:.4f}, "
                        f"mech3_f1_macro={row['mech3_f1_macro_mean']:.4f}±{row['mech3_f1_macro_std']:.4f}"
                    )
                    logging.info(f"        SMILES: {smiles_short}")
            chemical_summary.to_csv(
                ProtocolConfig.RESULT_DIR / f"{split_name}_per_chemical_summary.csv",
                index=False, float_format='%.4f'
            )
            logging.info(f"\nSaved: {split_name}_per_chemical_summary.csv ({len(chemical_summary)} chemicals)")

        # Ensemble predictions with probabilities
        logging.info("\n" + "=" * 70)
        logging.info("ENSEMBLE PREDICTIONS WITH PROBABILITY AVERAGING")
        logging.info("=" * 70)

        def ensemble_predict_with_probs(predictions_dict):
            """Compute ensemble predictions by averaging 4-class outcome probabilities across MC runs."""
            n_samples = len(predictions_dict)
            if n_samples == 0:
                raise ValueError("predictions_dict is empty!")
            sample_0 = predictions_dict[0]
            if len(sample_0['outcome_probs']) == 0:
                raise ValueError("No outcome probabilities stored! Check that evaluate_outcome_model returns outcome_probs.")
            outcome_probs_all = []
            for i in range(n_samples):
                outcome_probs_all.append(np.array(predictions_dict[i]['outcome_probs']))
            outcome_probs_all = np.array(outcome_probs_all)  # (n_samples, n_mc_runs, 4)
            outcome_probs_mean = outcome_probs_all.mean(axis=1)
            outcome_probs_std = outcome_probs_all.std(axis=1)
            outcome_ensemble = outcome_probs_mean.argmax(axis=1)
            return outcome_ensemble, outcome_probs_mean, outcome_probs_std

        val_outcome_ensemble, val_outcome_probs_mean, val_outcome_probs_std = ensemble_predict_with_probs(val_predictions)
        val_ensemble_metrics = generate_outcome_classification_report(
            val_outcome_true_saved, val_outcome_ensemble,
            'val_ensemble', ProtocolConfig.RESULT_DIR
        )
        test_outcome_ensemble, test_outcome_probs_mean, test_outcome_probs_std = ensemble_predict_with_probs(test_predictions)
        test_ensemble_metrics = generate_outcome_classification_report(
            test_outcome_true_saved, test_outcome_ensemble,
            'test_ensemble', ProtocolConfig.RESULT_DIR,
            iteration=None,
            outcome_probs_mean=test_outcome_probs_mean,
            outcome_probs_std=test_outcome_probs_std,
            mc_iteration_predictions=mc_iteration_predictions['test']
        )
        report_src = ProtocolConfig.RESULT_DIR / "test_ensemble_outcome_report.txt"
        report_same_dir = Path(__file__).resolve().parent / "test_ensemble_outcome_report.txt"
        if report_src.exists():
            shutil.copy2(report_src, report_same_dir)
            logging.info(f"  Copied test_ensemble_outcome_report.txt to script dir: {report_same_dir}")
        logging.info("\nEnsemble Results (Probability Averaging Across MC Iterations):")
        logging.info(
            f"  Val  - mech3_acc: {val_ensemble_metrics['mech3_acc']:.4f}, mech3_f1_macro: {val_ensemble_metrics['mech3_f1_macro']:.4f}"
        )
        logging.info(
            f"  Test - mech3_acc: {test_ensemble_metrics['mech3_acc']:.4f}, mech3_f1_macro: {test_ensemble_metrics['mech3_f1_macro']:.4f}"
        )
        logging.info("\nComparison: MC Iterations (Mean ± SD) vs Ensemble (Prob Averaging):")
        logging.info(f"  Validation Outcome Accuracy:")
        logging.info(f"    MC Iterations:  {pd.DataFrame(mc_metrics['val'])['mech3_acc'].mean():.4f} ± {pd.DataFrame(mc_metrics['val'])['mech3_acc'].std():.4f}")
        logging.info(f"    Ensemble:       {val_ensemble_metrics['mech3_acc']:.4f}")
        logging.info(f"  Test Outcome Accuracy:")
        logging.info(f"    MC Iterations:  {pd.DataFrame(mc_metrics['test'])['mech3_acc'].mean():.4f} ± {pd.DataFrame(mc_metrics['test'])['mech3_acc'].std():.4f}")
        logging.info(f"    Ensemble:       {test_ensemble_metrics['mech3_acc']:.4f}")
        final_outcome_labels_get = lambda k: OUTCOME_LABEL_NAMES.get(k, "ignored") if 0 <= k <= 3 else "ignored"
        logging.info(f"\nTest Set Probability Summary (Mean ± SD):")
        for idx in OUTCOME_LABELS:
            logging.info(f"  {OUTCOME_LABEL_NAMES[idx]:12s}: {test_outcome_probs_mean[:, idx].mean():.4f} ± {test_outcome_probs_std[:, idx].mean():.4f}")
        test_prob_data = []
        for i in range(len(test_outcome_true_saved)):
            true_final = int(test_outcome_true_saved[i]) if 0 <= test_outcome_true_saved[i] <= 3 else -1
            pred_final = int(test_outcome_ensemble[i]) if 0 <= test_outcome_ensemble[i] <= 3 else -1
            row = {
                'sample_idx': i,
                'true_outcome': test_outcome_true_saved[i],
                'pred_outcome': test_outcome_ensemble[i],
                'true_final_outcome': final_outcome_labels_get(true_final),
                'pred_final_outcome': final_outcome_labels_get(pred_final),
            }
            for idx in OUTCOME_LABELS:
                name = OUTCOME_LABEL_NAMES[idx]
                row[f'prob_{name}_mean'] = test_outcome_probs_mean[i, idx]
                row[f'prob_{name}_std'] = test_outcome_probs_std[i, idx]
            test_prob_data.append(row)
        test_prob_df = pd.DataFrame(test_prob_data)
        test_prob_df.to_csv(ProtocolConfig.RESULT_DIR / "test_ensemble_probabilities.csv",
                            index=False, float_format='%.6f')
        logging.info(f"  Saved test ensemble probabilities: {len(test_prob_df):,} samples")
        logging.info(f"  File: test_ensemble_probabilities.csv")
        _df = test_loader.dataset.df
        test_meta_cols = ['SMILES', 'Protocol_name'] if 'SMILES' in _df.columns else ['Protocol_name']
        if 'Tox21_id' in _df.columns:
            test_meta_cols = ['Tox21_id'] + test_meta_cols
        test_meta = _df[test_meta_cols].copy().reset_index(drop=True)
        ground_truth_list = [final_outcome_labels_get(int(test_outcome_true_saved[i])) for i in range(len(test_outcome_true_saved))]
        fmt = lambda m, s: f"{m:.3f}(±{s:.3f})"
        test_ac50_stack = np.array([mc_iteration_predictions['test'][k]['ac50_pred'] for k in range(len(mc_iteration_predictions['test']))])
        test_ac50_mean = test_ac50_stack.mean(axis=0)
        test_ac50_std = np.nan_to_num(test_ac50_stack.std(axis=0), nan=0.0)
        test_ac50_true = _df['ac50_log'].values if 'ac50_log' in _df.columns else np.full(len(test_meta), np.nan)
        pred_final_for_ac50 = test_outcome_ensemble
        test_pred_dict = {('Tox21_ID' if c == 'Tox21_id' else c): test_meta[c].values for c in test_meta.columns}
        test_predictions_df = pd.DataFrame({
            **test_pred_dict,
            'ground_truth': ground_truth_list,
            'prob_inactive': [fmt(test_outcome_probs_mean[i, 0], test_outcome_probs_std[i, 0]) for i in range(len(test_outcome_probs_mean))],
            'prob_agonist': [fmt(test_outcome_probs_mean[i, 1], test_outcome_probs_std[i, 1]) for i in range(len(test_outcome_probs_mean))],
            'prob_antagonist': [fmt(test_outcome_probs_mean[i, 2], test_outcome_probs_std[i, 2]) for i in range(len(test_outcome_probs_mean))],
            'prob_cytotoxic': [fmt(test_outcome_probs_mean[i, 3], test_outcome_probs_std[i, 3]) for i in range(len(test_outcome_probs_mean))],
            'ac50_log10_true': [f"{test_ac50_true[i]:.3f}" if pd.notna(test_ac50_true[i]) else "N/A" for i in range(len(test_ac50_true))],
            'ac50_log10_pred': [
                fmt(test_ac50_mean[i], test_ac50_std[i]) if pred_final_for_ac50[i] != 0 else "N/A"
                for i in range(len(test_ac50_mean))
            ],
        })
        test_predictions_df.to_csv(ProtocolConfig.RESULT_DIR / "test_predictions.csv", index=False)
        logging.info(
            f"  Saved test_predictions.csv (…, ground_truth, probs in order "
            f"[{', '.join(OUTCOME_CANONICAL_ORDER)}] = indices 0–3, ac50…), n={len(test_predictions_df):,}"
        )
        val_prob_data = []
        for i in range(len(val_outcome_true_saved)):
            true_final = int(val_outcome_true_saved[i]) if 0 <= val_outcome_true_saved[i] <= 3 else -1
            pred_final = int(val_outcome_ensemble[i]) if 0 <= val_outcome_ensemble[i] <= 3 else -1
            row = {
                'sample_idx': i,
                'true_outcome': val_outcome_true_saved[i],
                'pred_outcome': val_outcome_ensemble[i],
                'true_final_outcome': final_outcome_labels_get(true_final),
                'pred_final_outcome': final_outcome_labels_get(pred_final),
            }
            for idx in OUTCOME_LABELS:
                row[f'prob_{OUTCOME_LABEL_NAMES[idx]}_mean'] = val_outcome_probs_mean[i, idx]
                row[f'prob_{OUTCOME_LABEL_NAMES[idx]}_std'] = val_outcome_probs_std[i, idx]
            val_prob_data.append(row)
        val_prob_df = pd.DataFrame(val_prob_data)
        val_prob_df.to_csv(ProtocolConfig.RESULT_DIR / "val_ensemble_probabilities.csv",
                           index=False, float_format='%.6f')
        logging.info(f"  Saved val ensemble probabilities: {len(val_prob_df):,} samples")
        logging.info("\n" + "=" * 70)
        logging.info("ENSEMBLE PER-PROTOCOL AND PER-CHEMICAL ANALYSIS")
        logging.info("=" * 70)
        test_ensemble_protocol_results = compute_per_group_metrics(
            test_outcome_true_saved, test_outcome_ensemble,
            test_protocols_saved, 'protocol'
        )
        test_ensemble_protocol_results.to_csv(
            ProtocolConfig.RESULT_DIR / "test_ensemble_per_protocol.csv",
            index=False, float_format='%.4f'
        )
        logging.info(f"\nEnsemble (Test) - Per-Protocol:")
        logging.info(f"  Saved: test_ensemble_per_protocol.csv ({len(test_ensemble_protocol_results)} protocols)")
        top_ensemble_protocols = test_ensemble_protocol_results.nlargest(5, 'n_samples')
        for _, row in top_ensemble_protocols.iterrows():
            logging.info(
                f"  {row['protocol']:40s}: n={row['n_samples']:4d}, "
                f"mech3_acc={row['mech3_acc']:.4f}, mech3_f1_macro={row['mech3_f1_macro']:.4f}"
            )
        test_ensemble_chemical_results = compute_per_group_metrics(
            test_outcome_true_saved, test_outcome_ensemble,
            test_smiles_saved, 'chemical'
        )
        test_ensemble_chemical_results.to_csv(
            ProtocolConfig.RESULT_DIR / "test_ensemble_per_chemical.csv",
            index=False, float_format='%.4f'
        )
        logging.info(f"\nEnsemble (Test) - Per-Chemical:")
        logging.info(f"  Saved: test_ensemble_per_chemical.csv ({len(test_ensemble_chemical_results)} chemicals)")
        logging.info(f"  Mean mech3_acc: {test_ensemble_chemical_results['mech3_acc'].mean():.4f}")
        logging.info(f"  Mean mech3_f1_macro: {test_ensemble_chemical_results['mech3_f1_macro'].mean():.4f}")
        ensemble_summary = pd.DataFrame({
            'Split': ['Validation', 'Test'],
            'mech3_acc': [val_ensemble_metrics['mech3_acc'], test_ensemble_metrics['mech3_acc']],
            'mech3_f1_macro': [val_ensemble_metrics['mech3_f1_macro'], test_ensemble_metrics['mech3_f1_macro']],
        })
        ensemble_summary.to_csv(ProtocolConfig.RESULT_DIR / "ensemble_summary.csv", index=False, float_format='%.4f')


    # -------------------------------------------------------------------------
    # External prediction: foundation models trained on 100% data (train+val+test)
    # Same N_MC_ITERATIONS, each iter trains on full data then predicts external.
    # Checkpoint saves at 1/3 and 2/3 of N_MC_ITERATIONS.
    # -------------------------------------------------------------------------
    logging.info("\n" + "=" * 70)
    logging.info("EXTERNAL DATASET PREDICTION (Foundation models on 100% data)")
    logging.info("=" * 70)
    if external_df_filtered is not None:
        full_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
        full_df_curve = aggregate_curves_allowed_cc2(full_df)
        full_df_curve = prepare_flat_outcome_labels(full_df_curve)
        full_ds = ProtocolSpecificDataset(full_df_curve, teacher_cls_df, protocol_to_idx)
        # Same emphasis as main MC loop (ProtocolConfig.EMPHASIS_FACTOR on active outcome classes)
        foundation_outcome_weights = compute_outcome_class_weights(
            full_df_curve,
            emphasis_active=getattr(ProtocolConfig, "EMPHASIS_FACTOR", 1.0),
            max_weight=10.0,
        )
        n_chem_e = len(external_df_filtered)
        n_proto_e = len(protocol_names)
        external_running_mean = np.zeros((n_chem_e, n_proto_e, 4), dtype=np.float64)
        external_running_M2 = np.zeros((n_chem_e, n_proto_e, 4), dtype=np.float64)
        external_running_mean_ac50 = np.zeros((n_chem_e, n_proto_e), dtype=np.float64)
        external_running_M2_ac50 = np.zeros((n_chem_e, n_proto_e), dtype=np.float64)
        n_external_iters = 0
        foundation_use_random_chemberta = getattr(ProtocolConfig, "USE_RANDOM_CHEMBERTA", False)
        foundation_use_cache = (
            not foundation_use_random_chemberta
            and (
                ProtocolConfig.FREEZE_CHEMBERTA_DISTILL
                or getattr(ProtocolConfig, "FREEZE_CHEMBERTA_OUTCOME", False)
            )
        )
        unique_smiles_f = None
        if foundation_use_cache:
            unique_smiles_f = set(full_ds.df["SMILES"].astype(str).str.strip()) | set(
                external_df_filtered["SMILES"].astype(str).str.strip()
            )
            logging.info(f"  Foundation: ChemBERTa cache will be rebuilt each MC iter for {len(unique_smiles_f):,} unique SMILES (100% data + external)")
        logging.info(f"  Foundation training on 100% data: {len(full_df_curve):,} (chem, protocol) pairs; external: {n_chem_e:,} chem × {n_proto_e} protocols, {ProtocolConfig.N_MC_ITERATIONS} MC iters")
        for mc_iter in range(ProtocolConfig.N_MC_ITERATIONS):
            logging.info(f"\n  Foundation MC iter {mc_iter + 1}/{ProtocolConfig.N_MC_ITERATIONS}")
            set_seed(
                ProtocolConfig.SEED + ProtocolConfig.N_MC_ITERATIONS + mc_iter,
                deterministic_cuda=getattr(ProtocolConfig, "DETERMINISTIC_CUDA", True),
            )
            if dr_dim is not None and chem_dim is not None:
                teacher_module = BidirectionalCrossAttnTeacher(
                    chem_dim=chem_dim,
                    dr_dim=dr_dim,
                    dr_len=15,
                    cls_dim=ProtocolConfig.CLS_DIM,
                    hidden_dim=ProtocolConfig.HIDDEN_DIM,
                    num_heads=8,
                    dropout=ProtocolConfig.DROPOUT,
                    with_outcome_heads=True,
                ).to(ProtocolConfig.DEVICE)
                ema_decay = getattr(ProtocolConfig, "TEACHER_EMA_DECAY", 0)
                teacher_ema = copy.deepcopy(teacher_module).to(ProtocolConfig.DEVICE) if 0 < ema_decay < 1 else None
            else:
                teacher_module = None
                teacher_ema = None
            shared_chemberta.load_state_dict(initial_chemberta_state)
            if foundation_use_cache and unique_smiles_f is not None:
                h_chem_cache_f = compute_chem_embedding_cache(
                    shared_chemberta, shared_tokenizer, list(unique_smiles_f), ProtocolConfig.DEVICE
                )
            else:
                h_chem_cache_f = None
            model_foundation = ProtocolSpecificStudentModel(
                chem_model_name=ProtocolConfig.CHEM_MODEL_NAME,
                num_protocols=len(protocol_names),
                cls_dim=ProtocolConfig.CLS_DIM,
                hidden_dim=ProtocolConfig.HIDDEN_DIM,
                dropout=ProtocolConfig.DROPOUT,
                freeze_chemberta=ProtocolConfig.FREEZE_CHEMBERTA_DISTILL,
                unfreeze_top_n=getattr(ProtocolConfig, 'CHEMBERTA_UNFREEZE_TOP_N', 0),
                use_cls_concat_teacher=(getattr(ProtocolConfig, "TEACHER_TYPE", "bi") == "cls"),
                # tokenizer=shared_tokenizer,
                # chemberta=shared_chemberta,
            ).to(ProtocolConfig.DEVICE)
            if foundation_use_random_chemberta:
                destroy_chemberta(model_foundation)
                reset_and_freeze_protocol_embedding(model_foundation)
            if getattr(ProtocolConfig, "DDP", False):
                model_foundation = torch.nn.parallel.DistributedDataParallel(model_foundation, device_ids=[ProtocolConfig.LOCAL_RANK])
            _foundation_module = model_foundation.module if hasattr(model_foundation, 'module') else model_foundation
            _foundation_module.set_chemberta_freeze(ProtocolConfig.FREEZE_CHEMBERTA_DISTILL)
            train_student_distillation_mc(
                full_ds, None, model_foundation, ProtocolConfig,
                protocol_to_idx, teacher_cls_df, mc_iter,
                teacher_module=teacher_module,
                teacher_ema=teacher_ema,
                h_chem_cache=None if foundation_use_random_chemberta else h_chem_cache_f,
            )
            _foundation_module.set_chemberta_freeze(ProtocolConfig.FREEZE_CHEMBERTA_OUTCOME)
            train_joint_outcome_prediction(
                full_ds, None, model_foundation, ProtocolConfig,
                foundation_outcome_weights,
                protocol_to_idx, teacher_cls_df, mc_iter,
                h_chem_cache=None if foundation_use_random_chemberta else (h_chem_cache_f if foundation_use_cache else None),
            )
            _foundation_for_pred = model_foundation.module if hasattr(model_foundation, 'module') else model_foundation
            external_probs, external_ac50 = predict_external_one_iter(
                _foundation_for_pred, external_df_filtered, protocol_names, protocol_to_idx, ProtocolConfig,
                h_chem_cache=None if foundation_use_random_chemberta else (h_chem_cache_f if ProtocolConfig.FREEZE_CHEMBERTA_OUTCOME else None),
            )
            n_external_iters = update_running_mean_m2(
                external_running_mean, external_running_M2, n_external_iters, external_probs
            )
            ac50_f = external_ac50.astype(np.float64)
            d_ac50 = ac50_f - external_running_mean_ac50
            external_running_mean_ac50 += d_ac50 / n_external_iters
            external_running_M2_ac50 += d_ac50 * (ac50_f - external_running_mean_ac50)
            # Checkpoint: save at 1/3 and 2/3 of N_MC_ITERATIONS
            n_total = ProtocolConfig.N_MC_ITERATIONS
            if n_total >= 3:
                c1 = int(np.ceil(n_total / 3))
                c2 = int(np.ceil(2 * n_total / 3))
                if n_external_iters == c1:
                    write_external_predictions_csv(
                        external_df_filtered, protocol_names,
                        external_running_mean, external_running_M2, n_external_iters, ProtocolConfig,
                        running_mean_ac50=external_running_mean_ac50,
                        running_M2_ac50=external_running_M2_ac50,
                        output_suffix=f"checkpoint_{n_external_iters}",
                    )
                elif n_external_iters == c2:
                    write_external_predictions_csv(
                        external_df_filtered, protocol_names,
                        external_running_mean, external_running_M2, n_external_iters, ProtocolConfig,
                        running_mean_ac50=external_running_mean_ac50,
                        running_M2_ac50=external_running_M2_ac50,
                        output_suffix=f"checkpoint_{n_external_iters}",
                    )
        if n_external_iters > 0:
            write_external_predictions_csv(
                external_df_filtered, protocol_names,
                external_running_mean, external_running_M2, n_external_iters, ProtocolConfig,
                running_mean_ac50=external_running_mean_ac50,
                running_M2_ac50=external_running_M2_ac50,
            )
            logging.info(f"  external_predictions.csv: one row per chemical, mean ± SD over {n_external_iters} foundation MC iters (trained on 100% data).")
        else:
            logging.info("  No external predictions produced.")
    else:
        logging.info("  No external predictions (data not loaded or empty).")

    logging.info("\n" + "=" * 70)
    logging.info("JOINT TRAINING COMPLETE")
    logging.info("=" * 70)
    
    return model


if __name__ == "__main__":
    main()


