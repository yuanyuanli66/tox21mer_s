"""
Branch-routed Monte Carlo student (single GPU): mechanism vs non-mechanism heads by assay Mode, optional AC50.

**Pipeline:** Phase 1 (optional): ``--phase1-dr-teacher`` (``TEACHER_TYPE``: bi/mean/cls/fusion/none) and/or
``--phase1-chem-biolink-teacher`` (ChemBERTa×BioLinkBERT, no DR).
``BRANCH_STRUCTURE_MODE=chem_text``: deployable student is ChemBERTa×protocol-text fusion; optional Phase 1 distills
``z`` toward the primary teacher (``--phase1-dr-teacher``) when ``--phase1-distill-on`` is set (default off in
config — use ``--phase1-distill-off`` for Phase-2-only). Phase 2 fits masked CE
on the mechanism head (3-class Mode-masked: agonist / antagonist / inactive; cytotoxic collapsed → unsupervised) and non-mech head
(2-class). ``BRANCH_AC50``: ``joint`` adds AC50 in Phase 2; ``phase2b`` runs a separate AC50 stage with heads frozen;
``none`` skips AC50 training (eval preds NaN). Optional Phase 2 ChemBERTa / student-trunk freeze knobs and Phase 2b
trunk-freeze behavior are documented in ``config.py``. Activity cutoff: ``BRANCH_ACTIVITY_THRESHOLD`` (``None`` = search on val,
``argmax``, or fixed float).

**Eval / exports:** excluded MC-pool rows (``BRANCH_EVAL_EXCLUDED_POOL``), disallowed-CC2 holdout
(``BRANCH_EVAL_DROPPED_CC2_POOL``), throttled iter text reports + mid-run external CSVs and
``branch_mc_summary.*`` (``BRANCH_ITER_TEXT_REPORT_EVERY``), optional test
softmax CSVs (``BRANCH_WRITE_TEST_PREDICTION_CSVS``), and numbered ``Iter{k}/`` copies of the
internal test and external ensemble predictions every ``BRANCH_PREDICTION_SNAPSHOT_EVERY``
iterations (default 50; earlier folders are kept). AC50 correlation when the head is trained. MC summaries average
**per-iteration** val/test metrics (splits redrawn each iter via ``mc.mc_balanced_pool_then_split_smiles`` unless you
change that). With pan training + ``--external-protocol``, summaries also include
``test_external_protocol``: same TEST metrics restricted to MC test rows matching the external allowlist
(held-out Tox21 chemicals for that assay; not DSSTox external scoring). Skipped when ``--protocol`` already
makes TEST single-assay or the allowlist is the full panel. Default: **per-protocol** inactive:active balance
(``BRANCH_PER_PROTOCOL_BALANCE``), scoped by
``BRANCH_TRAIN_LOSS_BRANCHES``. External chemicals: **only** with ``--evaluate-external-chemical`` (``EXTERNAL_*`` in ``config.py``).
With ``EXTERNAL_LABELS_DIR`` set, each MC iter is also scored against collapse_outcome LOPAC labels
(``external_lopac_metrics_per_iteration.csv`` mean±SD in the summary) and the MC-averaged ensemble is
scored once (``external_lopac_ensemble_metrics.tsv``). Optional ``EXTERNAL_PROTOCOL_ALLOWLIST`` / CLI
``--external-protocol`` restricts **external inference**
protocols only (default: full panel); training stays pan-protocol unless ``--protocol`` is set.
If the external list is all mechanism Mode (e.g. bla-p2), Phase 2 / live-teacher CE use **mechanism loss only**;
all non-mechanism → non-mech loss only; mixed/full panel → both.
Preset ``er_agonist_viability`` = 3 ER agonist + viability protocols (mixed Mode → both losses).
``BRANCH_SINGLE_PROTOCOL`` / ``--protocol NAME``
restricts **MC training** (and external scoring) to one protocol while keeping the full protocol embedding table.
``BRANCH_UNION_PROTOCOLS`` (comma-separated assays) rebuilds a chemical-level union pool **in memory**
each launch (no pool pickle): active = OR across protocols; teacher CLS averaged over active assays only.
Pair with ``--protocol`` = a fresh pseudo-protocol name. ``BRANCH_CUSTOM_POOL_PATH`` (+ optional overlay)
still supports a prebuilt pickle if needed.
With a union/custom pool, ``--protocol`` must match the pool's single ``Protocol_name`` (pseudo-protocol).
Max ChemBERTa cosine vs all Tox21 SMILES in the full MC pool is computed once before MC.

**Embedding quality:** ``--embedding-after-mc`` or ``BRANCH_RUN_EMBEDDING_AFTER_MC`` (last iter, in-memory student), or
``--embedding-analysis --checkpoint ...`` (offline checkpoint, linear probes + UMAP/t-SNE).

**CLI:** ``python mc_ensemble_branch_meanpoolStudent_claude.py --phase1-dr-teacher cls --phase2-student-mode chem_text``.
**MC sharding:** manual: ``--mc-shard-index 0 --mc-num-shards 4`` per GPU; or internal:
``--mc-parallel-gpus 4 --output-dir .../run1`` (spawns 4 processes, merges automatically; supports
``--evaluate-external-chemical``).
Manual merge: ``python merge_branch_mc_shards.py --shard-dirs ... --output-dir .../merged``.
Legacy ``--phase1-teacher``, ``--teacher``, ``--branch-structure-mode`` still work (deprecation warning). Path overrides:
``--teacher-result-base``, ``--assay-backbone-dir``, ``--assay-embeddings-dir`` (embeddings default
``<backbone>/embeddings``). Also ``--cc2-use``, ``--use-random-chemberta``,
``--mse-alpha``, ``--branch-curve-distill`` / ``--no-branch-curve-distill``, ``--branch-curve-tok-distill-weight``,
``--evaluate-external-chemical``, repeatable ``--set KEY=VALUE`` (``--output-dir`` wins over ``--set RESULT_DIR``).
``COMBINED_DATA_PATH`` is fixed. ``--set BRANCH_ENABLE_EXTERNAL`` is reserved and stripped (use the flag only).

**Ops:** Too many open files → lower ``BRANCH_DATALOADER_NUM_WORKERS``. ``AF_UNIX path too long`` → short
``MULTIPROCESSING_TMPDIR`` or ``_configure_tmpdir`` symlink under ``/tmp``.
"""

import os
os.environ["TMPDIR"] = "/tmp/tox21_mp"
os.environ["TMP"] = "/tmp/tox21_mp"
os.environ["TEMP"] = "/tmp/tox21_mp"
os.makedirs("/tmp/tox21_mp", exist_ok=True)
# ChemBERTa: local HF hub cache only (avoid httpx ConnectTimeout on compute nodes).
from hf_cache import from_pretrained_local, load_chemberta_pair, prefer_local_hf_cache

prefer_local_hf_cache()
import tempfile
tempfile.tempdir = "/tmp/tox21_mp"

import argparse
import csv
import gc
import hashlib
import json
import pickle
import secrets
import logging
import math
import sys
import warnings
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem
from rdkit import DataStructs
from rdkit.Chem import AllChem, Descriptors
from rdkit.Chem import rdchem
from torch.utils.data import DataLoader, Subset

_CODE = Path(__file__).resolve().parent
if str(_CODE) not in sys.path:
    sys.path.insert(0, str(_CODE))

from config import (
    OUTCOME_CANONICAL_ORDER,
    ProtocolConfig,
    apply_runtime_data_paths,
    apply_teacher_type,
    refresh_path_module_aliases,
    set_seed,
    make_train_dataloader_repro_kwargs,
    log_core_knobs,
)
import tox21_mc_protocol_runtime as mc
from branch_fingerprints import BranchFingerprintResolver, build_branch_fingerprint_resolver
from destroy_chemberta import destroy_chemberta, reset_and_freeze_protocol_embedding

# Set in ``main`` when on-the-fly ToxPrint/Morgan generation is enabled (see ``collate_branch``).
_ACTIVE_BRANCH_FP_RESOLVER: Optional[BranchFingerprintResolver] = None
# Prefetched external fingerprint matrices (one row per external chemical), reused every MC iter.
# Keys: "smiles" (tuple of stripped SMILES), "toxprint" [N,D], optional "morgan" [N,bits].
_EXTERNAL_FP_CACHE: Dict[str, object] = {}

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from transformers import AutoConfig, AutoModel, AutoTokenizer

try:
    import umap
except ImportError:
    umap = None
except Exception:
    # Broken umap/numba (e.g. "no locator available" cache error) — optional; t-SNE embedding path still works.
    umap = None

get_autocast = mc.get_autocast
get_autocast_disabled = mc.get_autocast_disabled
get_scaler = mc.get_scaler


def _configure_tmpdir(cfg) -> Path:
    """Use ``RESULT_DIR/mp_tmp`` for multiprocessing files (or ``MULTIPROCESSING_TMPDIR``).

    Linux ``sockaddr_un.sun_path`` is only ~108 bytes, and ``multiprocessing`` creates listener
    socket names *under* ``TMPDIR``. Always expose a short ``/tmp`` symlink as ``TMPDIR`` while
    storing files in ``real_tmp`` so DataLoader worker FD sharing does not hit ``AF_UNIX path too long``.
    """
    raw = getattr(cfg, "MULTIPROCESSING_TMPDIR", None)
    if raw is None:
        real_tmp = Path(cfg.RESULT_DIR) / "mp_tmp"
    else:
        real_tmp = Path(str(raw)).expanduser().resolve()
    real_tmp.mkdir(parents=True, exist_ok=True)
    resolved = str(real_tmp.resolve())
    tag = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:10]
    bind: Path | None = None
    for _ in range(16):
        stub = Path("/tmp") / f"jm_{os.getpid()}_{secrets.token_hex(4)}_{tag[:6]}"
        if stub.exists() or stub.is_symlink():
            continue
        try:
            stub.symlink_to(real_tmp, target_is_directory=True)
        except OSError:
            continue
        bind = stub
        break
    if bind is None:
        raise OSError(
            f"Could not create a short /tmp symlink for multiprocessing TMPDIR (storage={resolved!r}). "
            "Set MULTIPROCESSING_TMPDIR to a short writable path."
        )
    logging.info(
        "Multiprocessing: storage path is %d chars; TMPDIR=%s -> %s",
        len(resolved),
        bind,
        real_tmp,
    )
    bind_dir = bind
    os.environ["TMPDIR"] = str(bind_dir)
    os.environ["TEMP"] = str(bind_dir)
    os.environ["TMP"] = str(bind_dir)
    tempfile.tempdir = str(bind_dir)
    return real_tmp


def _branch_ac50_flags(cfg):
    """Return (joint_ac50_in_phase2: bool, run_phase2b: bool). Config: ``BRANCH_AC50`` = phase2b | joint | none."""
    m = getattr(cfg, "BRANCH_AC50", "phase2b")
    key = str(m).strip().lower()
    if key == "joint":
        return True, False
    if key in ("none", "off", "skip"):
        return False, False
    if key == "phase2b":
        return False, True
    logging.warning("Unknown BRANCH_AC50=%r; using phase2b.", m)
    return False, True


def _branch_ac50_head_trained(cfg) -> bool:
    """True if AC50 head receives supervised updates (joint Phase 2 or Phase 2b)."""
    joint, run2b = _branch_ac50_flags(cfg)
    return bool(joint or run2b)


def _should_write_branch_iter_text_reports(mc_iter: int, n_mc: int, every: int) -> bool:
    """Throttle per-iter dumps gated by ``BRANCH_ITER_TEXT_REPORT_EVERY``.

    Covers: outcome reports, branch diagnostics txt, ``activity_threshold_iter*.json``,
    mid-run overwrite of external MC-ensemble CSVs, and mid-run ``branch_mc_summary.*``
    (same cadence; final write after all MCs still runs).

    ``every <= 0`` → never write; ``every == 1`` → every iter; else every N iters plus the last.
    """
    e = int(every)
    if e <= 0:
        return False
    if e == 1:
        return True
    n = int(n_mc)
    return (mc_iter % e == 0) or (mc_iter == n - 1)


def archive_mc_prediction_snapshot(
    result_dir: Path,
    n_completed: int,
    *,
    mc_metrics,
    accum_mech_test,
    accum_nonmech_test,
    write_test_pred_csvs: bool,
    external_accum,
    protocol_branch_map,
    n_mc_iterations_config: int,
    n_external_chemicals: int,
    force: bool = False,
) -> None:
    """Write internal and external ensemble predictions under ``Iter{n}/``.

    ``RESULT_DIR`` copies stay on the ``BRANCH_ITER_TEXT_REPORT_EVERY`` overwrite cadence.
    This archive is a new directory per completed-iteration count, so ``Iter50`` is not
    replaced when ``Iter100`` is written. A repeat of the same count replaces only that folder.
    """
    every = int(getattr(ProtocolConfig, "BRANCH_PREDICTION_SNAPSHOT_EVERY", 50))
    n_done = int(n_completed)
    if every <= 0 or n_done <= 0:
        return
    if not force and (n_done % every != 0):
        return
    snap = Path(result_dir) / f"Iter{n_done}"
    snap.mkdir(parents=True, exist_ok=True)
    logging.info(
        "Archiving predictions after %s MC iterations to %s (earlier Iter* folders are kept).",
        n_done,
        snap,
    )
    if write_test_pred_csvs:
        write_branch_test_prediction_mc_csvs(accum_mech_test, accum_nonmech_test, snap)
    if external_accum:
        write_external_branch_mc_ensemble_csvs(
            external_accum,
            protocol_branch_map,
            snap,
            int(n_mc_iterations_config),
            n_external_chemicals=int(n_external_chemicals),
        )
    log_and_save_branch_mc_summary(mc_metrics, snap)


def _parse_activity_threshold(cfg):
    """Return (thr_fixed: float | None, thr_tune: bool). ``thr_tune`` False means use activity argmax (no p-active cutoff)."""
    raw = getattr(cfg, "BRANCH_ACTIVITY_THRESHOLD", None)
    if raw is None:
        raw = getattr(cfg, "BRANCH_ACTIVITY_THRESHOLD_FIXED", None)
    if isinstance(raw, str) and raw.strip().lower() == "argmax":
        return None, False
    if raw is None:
        return None, True
    return float(raw), False


# Mechanism head (3-class): 0=agonist, 1=antagonist, 2=inactive; -1=ignore (Mode-mismatched / cytotoxic)
# Mode-masked labels: agonist Mode → {0,2}; antagonist Mode → {1,2} (see compute_branch_label_arrays).
# Non-mech head (2-class CrossEntropyLoss): 0=active, 1=inactive; -1=ignore
NONMECH_CLASS_ACTIVE = 0
NONMECH_CLASS_INACTIVE = 1
# Indices must match ``mech3_label`` / ``compute_branch_label_arrays``.
MECH3_CLASS_NAMES = ("agonist", "antagonist", "inactive")


def nonmech2_f1_from_label_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Binary F1 for non-mechanism head (pos_label=active=0)."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if y_true.size == 0:
        return float("nan")
    return float(
        f1_score(
            y_true,
            y_pred,
            labels=[NONMECH_CLASS_ACTIVE, NONMECH_CLASS_INACTIVE],
            pos_label=NONMECH_CLASS_ACTIVE,
            average="binary",
            zero_division=0,
        )
    )


def mech_ag_ant_f1_from_label_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean F1 over mech active classes that appear in ``y_true`` (agonist=0 and/or antagonist=1).

    Inactive (class 2) is never averaged in. Missing active classes are omitted.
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


def mech_macro_f1_from_label_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """3-class mech macro-F1 over labels with true support only."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    if y_true.size == 0:
        return float("nan")
    labels = sorted({int(x) for x in y_true.tolist() if 0 <= int(x) <= 2})
    if not labels:
        return float("nan")
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def normalize_branch_phase2_early_stop_metric(raw: str) -> str:
    """Normalize early-stop metric name for branch Phase 2."""
    x = str(raw).strip().lower().replace("-", "_")
    if x in ("loss",):
        return "loss"
    if x in ("auto", "branch_auto", "pool_auto"):
        return "auto"
    if x in ("macro_f1", "macrof1", "mech_macro_f1", "mech_3class_f1"):
        return "macro_f1"
    if x in (
        "mech_ag_ant_f1",
        "ag_ant_f1",
        "mech_agonist_antagonist_f1",
        "agonist_antagonist_f1",
        "mech_ag_ant",
        "mech2_f1",
        "mech_active_f1",
        "mech_f1",
    ):
        return "mech_ag_ant_f1"
    if x in (
        "nonmech2_f1",
        "nonmech_f1",
        "nonmech_active_f1",
        "non_mechanism_f1",
        "nonmechanism_f1",
    ):
        return "nonmech2_f1"
    raise ValueError(
        f"Invalid branch Phase 2 early-stop metric {raw!r}; use "
        "'loss', 'auto', 'macro_f1', 'mech_ag_ant_f1', or 'nonmech2_f1'."
    )


def _parse_branch_phase2_early_stop_metric(cfg) -> str:
    _branch_es = getattr(cfg, "BRANCH_PHASE2_EARLY_STOP_METRIC", None)
    raw = _branch_es if _branch_es is not None else getattr(cfg, "OUTCOME_EARLY_STOP_METRIC", "loss")
    return normalize_branch_phase2_early_stop_metric(raw)


def infer_pool_branch_kind(df: pd.DataFrame) -> str:
    """Classify a labeled pool as mechanism / nonmechanism / mixed / unknown (by Mode routing)."""
    if df is None or len(df) == 0 or "branch_is_mech" not in df.columns:
        return "unknown"
    br = pd.to_numeric(df["branch_is_mech"], errors="coerce").fillna(-1).astype(int)
    n_m = int((br == 1).sum())
    n_nm = int((br == 0).sum())
    if n_m > 0 and n_nm == 0:
        return "mechanism"
    if n_nm > 0 and n_m == 0:
        return "nonmechanism"
    if n_m > 0 and n_nm > 0:
        return "mixed"
    return "unknown"


def summarize_mech_active_classes(df: pd.DataFrame) -> Dict[str, int]:
    """Counts of mech3 supervised classes in a pool (agonist/antagonist/inactive)."""
    out = {"agonist": 0, "antagonist": 0, "inactive": 0}
    if df is None or len(df) == 0:
        return out
    br = pd.to_numeric(df.get("branch_is_mech"), errors="coerce").fillna(-1).astype(int)
    if "mech3_label" in df.columns:
        mech = pd.to_numeric(df["mech3_label"], errors="coerce").fillna(-1).astype(int)
    elif "mechanism_label" in df.columns:
        mech = pd.to_numeric(df["mechanism_label"], errors="coerce").fillna(-1).astype(int)
    else:
        return out
    m = (br == 1) & (mech >= 0) & (mech <= 2)
    vc = mech[m].value_counts()
    out["agonist"] = int(vc.get(0, 0))
    out["antagonist"] = int(vc.get(1, 0))
    out["inactive"] = int(vc.get(2, 0))
    return out


def resolve_phase2_early_stop_metric_for_pool(cfg, pool_df: pd.DataFrame) -> str:
    """Pick a Phase-2 early-stop metric that matches the pool's branch and class support.

    Works for **any** Tox21 protocol (not ER-specific):
      - non-mechanism Mode → ``nonmech2_f1`` (active vs inactive)
      - mechanism Mode → ``mech_ag_ant_f1`` (mean over agonist and/or antagonist present in labels;
        inactive always available for CE but not part of that score)
      - mixed / unknown → keep requested metric, or ``loss`` if ``auto``
    """
    requested = _parse_branch_phase2_early_stop_metric(cfg)
    kind = infer_pool_branch_kind(pool_df)
    mech_counts = summarize_mech_active_classes(pool_df)
    if requested == "auto":
        if kind == "nonmechanism":
            chosen = "nonmech2_f1"
        elif kind == "mechanism":
            chosen = "mech_ag_ant_f1"
        else:
            chosen = "loss"
        logging.info(
            "BRANCH_PHASE2_EARLY_STOP_METRIC=auto → %s (pool branch=%s; mech counts ag/ant/in=%s/%s/%s)",
            chosen,
            kind,
            mech_counts["agonist"],
            mech_counts["antagonist"],
            mech_counts["inactive"],
        )
        return chosen
    if kind == "nonmechanism" and requested in ("mech_ag_ant_f1", "macro_f1"):
        logging.warning(
            "Pool is non-mechanism-only but early-stop metric=%s; switching to nonmech2_f1 "
            "(active vs inactive). Pass --branch-phase2-early-stop-metric loss|nonmech2_f1|auto to silence.",
            requested,
        )
        return "nonmech2_f1"
    if kind == "mechanism" and requested == "nonmech2_f1":
        logging.warning(
            "Pool is mechanism-only but early-stop metric=nonmech2_f1; switching to mech_ag_ant_f1."
        )
        return "mech_ag_ant_f1"
    if kind == "mechanism":
        logging.info(
            "Phase2 early-stop metric=%s (mechanism pool; supervised ag/ant/in=%s/%s/%s — "
            "absent active class omitted from mech_ag_ant_f1)",
            requested,
            mech_counts["agonist"],
            mech_counts["antagonist"],
            mech_counts["inactive"],
        )
    elif kind == "nonmechanism":
        logging.info("Phase2 early-stop metric=%s (non-mechanism pool: active vs inactive)", requested)
    return requested


_F1_EARLY_STOP_METRICS = frozenset({"macro_f1", "mech_ag_ant_f1", "nonmech2_f1"})


def apply_single_protocol_training_defaults(cfg, pool_df: pd.DataFrame) -> None:
    """Protocol-agnostic knobs for small single-protocol MC pools (any Mode / any assay).

    Does not hard-code ER names. Adjusts diagnostics cadence, early-stop metric to match branch,
    and shrinks pan-protocol batch sizes when still at default huge values.
    """
    # Keep BRANCH_ITER_TEXT_REPORT_EVERY as configured (pan default 10 = every 10th iter + last).
    # Enable branch diagnostics txt when cadence > 0; EVERY=0 disables outcome/threshold/diagnostics dumps.
    every = getattr(cfg, "BRANCH_ITER_TEXT_REPORT_EVERY", 10)
    try:
        every_i = int(every) if every is not None else 10
    except (TypeError, ValueError):
        every_i = 10
    if every_i > 0:
        cfg.WRITE_BRANCH_DIAGNOSTICS_TXT = True
    kind = infer_pool_branch_kind(pool_df)
    mech_counts = summarize_mech_active_classes(pool_df)
    # Prefer auto resolution unless user already set a compatible explicit metric.
    raw_es = getattr(cfg, "BRANCH_PHASE2_EARLY_STOP_METRIC", None)
    if raw_es is None or str(raw_es).strip().lower() in ("", "auto", "branch_auto", "pool_auto"):
        cfg.BRANCH_PHASE2_EARLY_STOP_METRIC = "auto"
    cfg.BRANCH_PHASE2_EARLY_STOP_METRIC = resolve_phase2_early_stop_metric_for_pool(cfg, pool_df)

    # Pan defaults (4096/2048) yield ~1 update/epoch on ~1k-row single-protocol trains.
    # Keep moderate sizes like 512; only clamp the huge pan defaults.
    bs = int(getattr(cfg, "BATCH_SIZE", 4096) or 4096)
    bso = int(getattr(cfg, "BATCH_SIZE_OUTCOME", 2048) or 2048)
    n = len(pool_df)
    if bs > 512:
        cfg.BATCH_SIZE = 512
    if bso > 512:
        cfg.BATCH_SIZE_OUTCOME = 512
    # Heads-only on a constant protocol embedding often collapses; unfreeze trunk unless user set False→True intentionally.
    # Only auto-unfreeze when still at the pan-protocol "freeze both" recipe.
    if bool(getattr(cfg, "BRANCH_PHASE2_FREEZE_SHARED_TRUNK", False)) and bool(
        getattr(cfg, "BRANCH_PHASE2_FREEZE_CHEMBERTA", True)
    ):
        cfg.BRANCH_PHASE2_FREEZE_SHARED_TRUNK = False
        logging.info(
            "Single-protocol: BRANCH_PHASE2_FREEZE_SHARED_TRUNK=False "
            "(heads-only + constant protocol emb collapses on small pools)."
        )
    logging.info(
        "Single-protocol training defaults: branch=%s n_pool=%s BATCH_SIZE=%s BATCH_SIZE_OUTCOME=%s "
        "early_stop=%s mech_ag/ant/in=%s/%s/%s freeze_trunk=%s",
        kind,
        f"{n:,}",
        cfg.BATCH_SIZE,
        cfg.BATCH_SIZE_OUTCOME,
        cfg.BRANCH_PHASE2_EARLY_STOP_METRIC,
        mech_counts["agonist"],
        mech_counts["antagonist"],
        mech_counts["inactive"],
        getattr(cfg, "BRANCH_PHASE2_FREEZE_SHARED_TRUNK", None),
    )


EXTERNAL_ALLOWED_ATOMS_DEFAULT = frozenset({"H", "C", "N", "O", "S", "P", "F", "Cl", "Br", "I"})


def outcome_pred_mech_flat_only(branch_is_mech: np.ndarray, mech_pred: np.ndarray) -> np.ndarray:
    """Map **mechanism-branch** 3-class argmax to flat ``outcome_label`` 0–3.

    Head: 0=agonist→flat 1, 1=antagonist→flat 2, 2=inactive→flat 0.
    Only ``branch_is_mech == 1`` rows are filled; all other rows are ``-1``.
    """
    br = np.asarray(branch_is_mech, dtype=np.int64).ravel()
    mp = np.asarray(mech_pred, dtype=np.int64).ravel()
    out = np.full(br.size, -1, dtype=np.int64)
    m = br == 1
    flat = np.full(int(m.sum()), -1, dtype=np.int64)
    sub = mp[m]
    flat[sub == 0] = 1
    flat[sub == 1] = 2
    flat[sub == 2] = 0
    out[m] = flat
    return out


def add_branch_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Branch-only labels (no top-level activity head). Routing by ``Mode``; losses are separate per branch.

    **Curve_class2** must fall in allowed active or inactive sets (``mc.CC2_NONMECH_ACTIVE`` / ``CC2_NONMECH_INACTIVE``)
    for a row to receive a non-ignored branch label; that is the only signal for *whether* CC2 supports active vs
    inactive (numeric classes), not the raw outcome string by itself.

    **Mechanism modes** (``MECH_ASSAY_MODES`` = agonist | antagonist only): prefer **collapsed assay outcome**
    (``outcome_collapsed`` from ``Assay_outcome``) **and** CC2 in the allowed sets on the row.
    Unknown / missing Assay_outcome → ``mech3_label`` = -1 (no CC2 imputation; Tox21 authors publish
    outcomes for the former-18 protocols in ``combined.txt``). Dual-Mode protocols are dropped upstream.
    Labels are 3-class Mode-masked (``mech3_label``):
      - agonist Mode: agonist (0) or inactive (2); Mode-mismatched antagonist → -1
      - antagonist Mode: antagonist (1) or inactive (2); Mode-mismatched agonist → -1
      - ``outcome_collapsed == "cytotoxic"``: ``mech3_label`` = -1
      - else ``mech3_label`` = -1

    **Non-mechanism modes** (``NONMECH_ASSAY_MODES``): **allowed CC2 only** — no assay outcome / ``outcome_collapsed``
    required for ``nonmech2_label``. CC2 ∈ active set → ``nonmech2_label`` = active; CC2 ∈ inactive set → inactive;
    else -1. Flat ``outcome_label`` may remain unknown (-1) without blocking non-mech supervision when CC2 is valid.

    ``activity_label`` / ``activity_label_cc2`` / ``assay_positive_label``: MC balancing — 1 = active (mech
    agonist/antagonist only: ``mech3`` 0–1; or non-mech CC2-active), 0 = inactive (mech ``mech3`` 2 or non-mech
    CC2-inactive), -1 = not used for balance (incl. mechanism cytotoxic / unsupervised mech rows). Non-mech CC2 rules
    are unchanged.
    """
    if "outcome_label" not in df.columns:
        df = mc.prepare_flat_outcome_labels(df)
    n = len(df)
    branch_is_mech, mech3, nonmech2 = mc.compute_branch_label_arrays(df, emit_mode_warnings=True)

    act_mc = np.full(n, -1, dtype=np.int64)
    m_sup = (branch_is_mech == 1) & (mech3 >= 0) & (mech3 <= 1)
    nm_sup = (branch_is_mech == 0) & (nonmech2 == NONMECH_CLASS_ACTIVE)
    act_mc[m_sup | nm_sup] = 1
    m_in = (branch_is_mech == 1) & (mech3 == 2)
    nm_in = (branch_is_mech == 0) & (nonmech2 == NONMECH_CLASS_INACTIVE)
    act_mc[m_in | nm_in] = 0

    df = df.copy()
    df["assay_positive_label"] = act_mc
    df["activity_label"] = act_mc
    df["activity_label_cc2"] = act_mc
    df["mechanism_label"] = mech3.copy()
    df["branch_is_mech"] = branch_is_mech
    df["mech3_label"] = mech3
    df["nonmech2_label"] = nonmech2
    df["tox2_label"] = nonmech2
    return df


def add_branch_labels_outcome_only_reference(df: pd.DataFrame) -> pd.DataFrame:
    """Branch labels for **evaluating** whitelist holdout curves (disallowed ``Curve_class2``).

    Uses :func:`mc.compute_branch_label_arrays_outcome_only` so mechanism / non-mechanism reference classes follow
    aggregated ``outcome_collapsed`` and ``Mode`` only, without requiring CC2 in the training allowed sets. Training
    supervision still uses :func:`add_branch_labels` on allowed-CC2 aggregates only.
    """
    if "outcome_label" not in df.columns:
        df = mc.prepare_flat_outcome_labels(df)
    n = len(df)
    branch_is_mech, mech3, nonmech2 = mc.compute_branch_label_arrays_outcome_only(df, emit_mode_warnings=False)
    act_mc = np.full(n, -1, dtype=np.int64)
    m_sup = (branch_is_mech == 1) & (mech3 >= 0) & (mech3 <= 1)
    nm_sup = (branch_is_mech == 0) & (nonmech2 == NONMECH_CLASS_ACTIVE)
    act_mc[m_sup | nm_sup] = 1
    m_in = (branch_is_mech == 1) & (mech3 == 2)
    nm_in = (branch_is_mech == 0) & (nonmech2 == NONMECH_CLASS_INACTIVE)
    act_mc[m_in | nm_in] = 0
    df = df.copy()
    df["assay_positive_label"] = act_mc
    df["activity_label"] = act_mc
    df["activity_label_cc2"] = act_mc
    df["mechanism_label"] = mech3.copy()
    df["branch_is_mech"] = branch_is_mech
    df["mech3_label"] = mech3
    df["nonmech2_label"] = nonmech2
    df["tox2_label"] = nonmech2
    return df


_REQUIRED_BRANCH_LABEL_COLUMNS = frozenset(
    {
        "outcome_label",
        "assay_positive_label",
        "activity_label",
        "activity_label_cc2",
        "mechanism_label",
        "branch_is_mech",
        "mech3_label",
        "nonmech2_label",
        "tox2_label",
    }
)


def _has_branch_labels(df: pd.DataFrame) -> bool:
    """Return True when the dataframe already carries the derived branch labels used by the dataset."""
    return _REQUIRED_BRANCH_LABEL_COLUMNS.issubset(df.columns)


def _assert_outcome_collapse_matches_model() -> None:
    """Guardrail: branch labels use ``mc.collapse_outcome``; backbone training uses ``model.collapse_outcome``.

    Gated by ``ProtocolConfig.BRANCH_ASSERT_COLLAPSE_OUTCOME_MATCH`` so normal runs skip importing ``model``.
    """
    import model as assay_model

    probes = [
        None,
        "inactive",
        "Inactive",
        "inconclusive",
        "active agonist",
        "inconclusive agonist",
        "inconclusive agonist (cytotoxic)",
        "active antagonist",
        "inconclusive antagonist (cytotoxic)",
        "not_a_real_label",
    ]
    for p in probes:
        if mc.collapse_outcome(p) != assay_model.collapse_outcome(p):
            raise RuntimeError(
                f"collapse_outcome mismatch for {p!r}: mc={mc.collapse_outcome(p)!r} "
                f"model={assay_model.collapse_outcome(p)!r}. Fix tox21_mc_protocol_runtime or model.py."
            )


def build_assay_metadata_vocabs(df: pd.DataFrame) -> Dict[str, Dict[str, int]]:
    """Vocabs for Target_category, Cell_type, Mode, Technology, is_ratio (same as model.py assay categoricals)."""
    import model as assay_model

    vocabs: Dict[str, Dict[str, int]] = {}
    for col in mc.ASSAY_METADATA_COLS:
        if col not in df.columns:
            vocabs[col] = {"Unknown": 0}
        else:
            vocabs[col] = assay_model.build_vocab(df[col], add_unknown=True)
    return vocabs


def _batch_assay_meta_to_device(batch: dict, device, *, non_blocking: bool = False) -> Optional[torch.Tensor]:
    t = batch.get("assay_meta_idxs")
    if t is None:
        return None
    return t.to(device, non_blocking=non_blocking)


def _batch_toxprint_to_device(
    batch: dict, device, *, non_blocking: bool = False
) -> Optional[torch.Tensor]:
    t = batch.get("toxprint")
    if t is None:
        return None
    return t.to(device, non_blocking=non_blocking)


def _batch_morgan_to_device(
    batch: dict, device, *, non_blocking: bool = False
) -> Optional[torch.Tensor]:
    t = batch.get("morgan")
    if t is None:
        return None
    return t.to(device, non_blocking=non_blocking)


def structure_mode_needs_toxprint(structure_mode: str) -> bool:
    return str(structure_mode).strip().lower() in ("toxprint", "both", "both_morgan")


def structure_mode_needs_morgan(structure_mode: str) -> bool:
    return str(structure_mode).strip().lower() == "both_morgan"


def _attach_structure_fingerprints_to_batch(out: dict, cfg) -> None:
    """Fill ``toxprint`` / ``morgan`` from SMILES when the fingerprint resolver is active.

    Always overwrite Dataset-prefilled ToxPrint when a resolver is active. Incomplete
    ``BRANCH_TOXPRINT_FEATURES_PATH`` lookups used to insert all-zero vectors, which
    suppressed on-the-fly generation because ``\"toxprint\" in out`` was already True.
    Policy: ToxPrint for any chemical = file hit **or** generate-on-miss; never rely on
    an external-library npz as the training fingerprint source.
    """
    global _ACTIVE_BRANCH_FP_RESOLVER
    resolver = _ACTIVE_BRANCH_FP_RESOLVER
    if resolver is None:
        return
    try:
        sm = _normalize_branch_structure_mode(str(getattr(cfg, "BRANCH_STRUCTURE_MODE", "chemberta")))
    except ValueError:
        return
    need_tp = structure_mode_needs_toxprint(sm)
    need_mg = structure_mode_needs_morgan(sm)
    if not need_tp and not need_mg:
        return
    smiles = out.get("smiles") or []
    if not smiles:
        return
    tox_t, morg_t = resolver.batch_tensors(
        smiles,
        need_toxprint=need_tp,
        need_morgan=need_mg,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    if tox_t is not None:
        out["toxprint"] = tox_t
    if morg_t is not None:
        out["morgan"] = morg_t


def _batch_text_to_device(
    batch: dict, device: torch.device, *, non_blocking: bool = False
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    t = batch.get("text_tokens")
    if t is None:
        return None, None
    m = batch.get("text_valid_mask")
    return t.to(device, non_blocking=non_blocking), (
        m.to(device, non_blocking=non_blocking) if m is not None else None
    )


def _branch_student_forward_kwargs(
    batch: dict, device: torch.device, *, non_blocking: bool = False
) -> Dict[str, torch.Tensor]:
    """Optional ``toxprint_vec``, tokenized SMILES, protocol text for branch students."""
    kw: Dict[str, torch.Tensor] = {}
    t = _batch_toxprint_to_device(batch, device, non_blocking=non_blocking)
    if t is not None:
        kw["toxprint_vec"] = t
    m = _batch_morgan_to_device(batch, device, non_blocking=non_blocking)
    if m is not None:
        kw["morgan_vec"] = m
    if batch.get("input_ids") is not None and batch.get("attention_mask") is not None:
        kw["input_ids"] = batch["input_ids"].to(device, non_blocking=non_blocking)
        kw["attention_mask"] = batch["attention_mask"].to(device, non_blocking=non_blocking)
    text_tok, text_m = _batch_text_to_device(batch, device, non_blocking=non_blocking)
    if text_tok is not None:
        kw["text_tokens"] = text_tok
        if text_m is not None:
            kw["text_valid_mask"] = text_m
    return kw


def branch_forward(
    model: nn.Module,
    smiles,
    protocol_idx: torch.Tensor,
    batch: dict,
    device: torch.device,
    *,
    h_chem_cache=None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified forward for :class:`BranchMeanPoolStudent` and :class:`BranchChemTextFusionModel`."""
    assay_meta = _batch_assay_meta_to_device(batch, device)
    fk = _branch_student_forward_kwargs(batch, device)
    return model(
        smiles,
        protocol_idx,
        h_chem_cache=h_chem_cache,
        assay_meta_idxs=assay_meta,
        **fk,
    )


def _phase1_chem_biolink_enabled(cfg) -> bool:
    """True when Phase 1 should use the offline ChemBERTa×BioLinkBERT fusion cache (no DR tokens)."""
    return bool(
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


def _phase1_distillation_enabled(cfg) -> bool:
    """True when Phase 1 embedding distillation is enabled (``PHASE1_DISTILLATION``; CLI ``--phase1-distill-on``)."""
    return bool(getattr(cfg, "PHASE1_DISTILLATION", False))


def _phase1_distill_skip_reason(cfg) -> str:
    """Human-readable reason Phase 1 is skipped (empty string if Phase 1 should run)."""
    if not _phase1_distillation_enabled(cfg):
        return "PHASE1_DISTILLATION=False (use --phase1-distill-on or --set PHASE1_DISTILLATION=True)"
    tt = str(getattr(cfg, "TEACHER_TYPE", "bi")).strip().lower()
    if tt == "none" and not _phase1_chem_biolink_enabled(cfg):
        return (
            "TEACHER_TYPE=none and PHASE1_CHEM_BIOLINK_TEACHER=False "
            "(use --phase1-chem-biolink-teacher for BioLink-only Phase 1)"
        )
    return ""


def _branch_skip_phase1_distill(cfg) -> bool:
    """Whether to skip Phase 1 embedding distillation.

    Controlled by ``PHASE1_DISTILLATION`` (CLI ``--phase1-distill-on`` / ``--phase1-distill-off``).
    When off, Phase 1 is skipped for all student modes and teacher types.

    ``TEACHER_TYPE=none``: no primary DR/CLS teacher; Phase 1 may still run for Chem×BioLinkBERT-only
    ablation when ``PHASE1_CHEM_BIOLINK_TEACHER`` is True (``--phase1-distill-on --phase1-dr-teacher none
    --phase1-chem-biolink-teacher``).
    """
    return bool(_phase1_distill_skip_reason(cfg))


def _load_branch_protocol_text_lookup(cfg) -> Optional[Dict[str, Dict[str, torch.Tensor]]]:
    path = getattr(cfg, "BRANCH_TEXT_TEACHER_TOKENS_PATH", None)
    if path is None:
        return None
    return mc.load_protocol_text_tokens(path)


_branch_collate_tokenizer = None


def _lazy_branch_collate_tokenizer():
    global _branch_collate_tokenizer
    if _branch_collate_tokenizer is None:
        _branch_collate_tokenizer = from_pretrained_local(
            AutoTokenizer.from_pretrained, ProtocolConfig.CHEM_MODEL_NAME
        )
    return _branch_collate_tokenizer


def _toxprint_npz_id_array(z, key_column: str):
    """Resolve which .npz array holds row ids (SMILES, compound_id, Tox21_id, …)."""
    k = str(key_column).strip()
    if not k:
        k = "SMILES"
    if k in z.files:
        return z[k]
    kl = k.lower()
    for name in z.files:
        if name.lower() == kl:
            return z[name]
    if kl == "smiles":
        for alt in ("smiles", "SMILES"):
            if alt in z.files:
                return z[alt]
    if kl in ("compound_id", "compound_ids"):
        for alt in ("compound_id", "compound_ids", "Compound_id", "Compound_ID", "Tox21_id", "tox21_id"):
            if alt in z.files:
                return z[alt]
    if kl == "tox21_id":
        for alt in ("Tox21_id", "tox21_id", "compound_id", "compound_ids"):
            if alt in z.files:
                return z[alt]
    if kl == "dtxsid":
        for alt in ("DTXSID", "dtxsid", "DTXSID_sample"):
            if alt in z.files:
                return z[alt]
    raise ValueError(
        f"ToxPrint .npz: no id array for BRANCH_TOXPRINT_KEY_COLUMN={key_column!r}. "
        f"Save an array named like your column (e.g. compound_id) or use common names; files={list(z.files)}"
    )


def load_branch_toxprint_features(path, toxprint_dim: int, key_column: str) -> Dict[str, np.ndarray]:
    """Load ToxPrint-style vectors into a dict keyed by str(id).strip() (SMILES, compound_id, …)."""
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"BRANCH_TOXPRINT_FEATURES_PATH not found: {p}")
    d = int(toxprint_dim)
    id_col = str(key_column).strip() or "SMILES"
    out: Dict[str, np.ndarray] = {}
    if p.suffix.lower() == ".npz":
        z = np.load(p, allow_pickle=True)
        ids = _toxprint_npz_id_array(z, id_col)
        # Prefer X / features (common sklearn-style); accept toxprint (e.g. smiles_toxprint.npz with SMILES + toxprint).
        if "X" in z.files:
            feat_key = "X"
        elif "features" in z.files:
            feat_key = "features"
        elif "toxprint" in z.files:
            feat_key = "toxprint"
        else:
            feat_key = None
        if feat_key is None:
            raise ValueError(
                "ToxPrint .npz must contain a float matrix array named 'X', 'features', or 'toxprint' [N, D]; "
                f"files={list(z.files)}"
            )
        x = np.asarray(z[feat_key], dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        n = min(len(ids), x.shape[0])
        for i in range(n):
            raw = ids[i]
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                continue
            key = str(raw).strip()
            if not key:
                continue
            row = np.asarray(x[i], dtype=np.float32).ravel()
            if row.size >= d:
                out[key] = row[:d].copy()
            else:
                pad = np.zeros(d, dtype=np.float32)
                pad[: row.size] = row
                out[key] = pad
        logging.info(
            "Loaded ToxPrint once into memory from %s: %s keys (id=%r), dim=%s "
            "(reused for every MC iteration; not re-read from disk).",
            p,
            f"{len(out):,}",
            id_col,
            d,
        )
        if len(out) == 0:
            logging.warning(
                "ToxPrint file %s (.npz) has no usable id→vector rows after parsing (id column=%r). "
                "Check BRANCH_TOXPRINT_KEY_COLUMN and that ids match your curve tables; training will use zero vectors.",
                p,
                id_col,
            )
        return out
    if p.suffix.lower() == ".csv":
        df = pd.read_csv(p, low_memory=False)
        if id_col not in df.columns:
            raise ValueError(f"ToxPrint .csv must contain id column {id_col!r}; got columns {list(df.columns)}")
        num_cols = [c for c in df.columns if c != id_col and pd.api.types.is_numeric_dtype(df[c])]
        if not num_cols:
            raise ValueError(f"ToxPrint .csv needs numeric columns besides {id_col!r}")
        mat = df[num_cols].to_numpy(dtype=np.float32)
        if mat.shape[1] >= d:
            mat = mat[:, :d]
        else:
            pad = np.zeros((mat.shape[0], d), dtype=np.float32)
            pad[:, : mat.shape[1]] = mat
            mat = pad
        for i, raw in enumerate(df[id_col]):
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                continue
            key = str(raw).strip()
            if key:
                out[key] = mat[i].copy()
        logging.info(
            "Loaded ToxPrint features from %s: %s rows (id=%r), first %s numeric cols → dim=%s",
            p,
            f"{len(out):,}",
            id_col,
            min(len(num_cols), d),
            d,
        )
        if len(out) == 0:
            logging.warning(
                "ToxPrint file %s (.csv) has no usable id→vector rows after parsing (id column=%r). "
                "Check BRANCH_TOXPRINT_KEY_COLUMN and file contents; training will use zero vectors.",
                p,
                id_col,
            )
        return out
    raise ValueError(f"Unsupported ToxPrint file type {p.suffix!r}; use .npz or .csv")


def _normalize_branch_structure_mode(raw: str) -> str:
    """Map config strings to ``chemberta`` | ``toxprint`` | ``both`` | ``chem_text``."""
    x = str(raw).strip().lower().replace("-", "_")
    if x in ("chemberta_only", "chembertaonly", "chemberta"):
        return "chemberta"
    if x in ("toxprint_only", "toxprintonly", "toxprint"):
        return "toxprint"
    if x in (
        "both",
        "chemberta_and_toxprint",
        "chemberta_toxprint",
        "chemberta_plus_toxprint",
        "chemberta_plus_tox_print",
    ):
        return "both"
    if x in (
        "both_morgan",
        "chemberta_toxprint_morgan",
        "chemberta_and_toxprint_and_morgan",
        "all_struct",
        "both_fp",
    ):
        return "both_morgan"
    if x in ("chem_text", "crossattn_text", "chem_text_fusion", "chemberta_text"):
        return "chem_text"
    raise ValueError(
        f"Invalid BRANCH_STRUCTURE_MODE {raw!r}; expected 'chemberta', 'toxprint', 'both', "
        "'both_morgan', or 'chem_text' (optional synonyms: chemberta_only, toxprint_only, …)."
    )


def _parse_cli_branch_structure_mode(value: str) -> str:
    """For ``argparse`` ``type=``: normalize to ``chemberta`` | ``toxprint`` | ``both`` | ``chem_text``."""
    try:
        return _normalize_branch_structure_mode(value.strip())
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


_PHASE1_DR_TEACHER_CLI_CHOICES = ("bi", "fusion", "cls", "mean", "none")
# Readable aliases for ``--phase1-dr-teacher`` (all map to ProtocolConfig.TEACHER_TYPE).
_PHASE1_DR_TEACHER_CLI_ALIASES = {
    "dr": "bi",
    "dr_crossattn": "bi",
    "dr_cross_attn": "bi",
    "chem_dr": "bi",
    "chem_dr_crossattn": "bi",
    "dr_mean": "mean",
    "dr_meanpool": "mean",
    "dr_mean_pool": "mean",
    "meanpool": "mean",
    "assay_cls": "cls",
    "assay": "cls",
    "off": "none",
    "skip": "none",
}


def _normalize_phase1_dr_teacher_cli(raw: str) -> str:
    """Map CLI string to canonical ``bi`` | ``fusion`` | ``cls`` | ``mean`` | ``none`` (ProtocolConfig.TEACHER_TYPE)."""
    x = str(raw).strip().lower().replace("-", "_")
    if x in _PHASE1_DR_TEACHER_CLI_ALIASES:
        return _PHASE1_DR_TEACHER_CLI_ALIASES[x]
    if x in _PHASE1_DR_TEACHER_CLI_CHOICES:
        return x
    raise ValueError(
        f"Invalid phase-1 DR teacher {raw!r}; use bi | mean | cls | fusion | none "
        f"(aliases: dr_crossattn→bi, dr_meanpool→mean, assay_cls→cls)."
    )


def _parse_cli_phase1_dr_teacher(value: str) -> str:
    try:
        return _normalize_phase1_dr_teacher_cli(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from e


_PHASE1_DR_TEACHER_HELP = (
    "Phase 1 DR/CLS primary teacher (ProtocolConfig.TEACHER_TYPE). "
    "bi = Chem×DR cross-attn; mean = DR mean-pool; cls = assay CLS (no dr_tokens); fusion = Chem+DR self-attn. "
    "none = no DR/CLS distill (pair with --phase1-chem-biolink-teacher for BioLinkBERT-only Phase 1). "
    "Aliases: dr_crossattn→bi, dr_meanpool→mean, assay_cls→cls. Default bi."
)


def _resolve_phase1_dr_teacher_cli(args: argparse.Namespace, parser: argparse.ArgumentParser) -> str:
    """``--phase1-dr-teacher`` (preferred) or deprecated ``--phase1-teacher`` / ``--teacher``; default ``bi``."""
    dr = getattr(args, "phase1_dr_teacher", None)
    legacy_p1 = getattr(args, "phase1_teacher_deprecated", None)
    legacy_teacher = getattr(args, "teacher_deprecated", None)
    if sum(x is not None for x in (dr, legacy_p1, legacy_teacher)) > 1:
        parser.error("Pass only one of --phase1-dr-teacher, --phase1-teacher (deprecated), and --teacher (deprecated).")
    if legacy_teacher is not None:
        warnings.warn(
            "CLI: --teacher is deprecated; use --phase1-dr-teacher.",
            DeprecationWarning,
            stacklevel=2,
        )
        return legacy_teacher
    if legacy_p1 is not None:
        warnings.warn(
            "CLI: --phase1-teacher is deprecated; use --phase1-dr-teacher.",
            DeprecationWarning,
            stacklevel=2,
        )
        return legacy_p1
    return dr if dr is not None else "bi"


def _resolve_phase2_student_mode_cli(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> Optional[str]:
    """``--phase2-student-mode`` (preferred) or deprecated ``--branch-structure-mode``; else config default."""
    mode = getattr(args, "phase2_student_mode", None)
    legacy = getattr(args, "branch_structure_mode_deprecated", None)
    if mode is not None and legacy is not None:
        parser.error(
            "Pass only one of --phase2-student-mode and --branch-structure-mode (deprecated)."
        )
    if legacy is not None:
        warnings.warn(
            "CLI: --branch-structure-mode is deprecated; use --phase2-student-mode "
            "(chemberta|toxprint|both|chem_text).",
            DeprecationWarning,
            stacklevel=2,
        )
        return legacy
    return mode


def _branch_toxprint_generate_on_miss(cfg, structure_mode: str) -> bool:
    """Whether missing ToxPrint ids should be generated (any dataset: train or external).

    Enabled when ``BRANCH_GENERATE_FINGERPRINTS`` is True, or when structure mode is
    ``toxprint`` / ``both`` / ``both_morgan``. Independent of ``EXTERNAL_DATA_PATH``.
    """
    if bool(getattr(cfg, "BRANCH_GENERATE_FINGERPRINTS", False)):
        return True
    sm = str(structure_mode).strip().lower()
    return sm in ("both", "both_morgan", "toxprint")


def _branch_toxprint_from_cfg(cfg) -> Tuple[Optional[Dict[str, np.ndarray]], int, str]:
    """Load ToxPrint lookup(s) for structure modes that need them.

    Policy (internal and external chemicals alike):
      1. Prefer a provided fingerprint table (``BRANCH_TOXPRINT_FEATURES_PATH``).
      2. Optionally merge ``EXTERNAL_TOXPRINT_FEATURES_PATH`` as *additional* cache keys
         (never replace the branch/training table).
      3. Any id still missing is generated on the fly when generate-on-miss is enabled.

    Do **not** point ``BRANCH_TOXPRINT_FEATURES_PATH`` at an external-library-only shard.
    """
    dim = int(getattr(cfg, "BRANCH_TOXPRINT_IN_DIM", 729))
    key_col = str(getattr(cfg, "BRANCH_TOXPRINT_KEY_COLUMN", "SMILES")).strip() or "SMILES"
    try:
        sm = _normalize_branch_structure_mode(str(getattr(cfg, "BRANCH_STRUCTURE_MODE", "chemberta")).strip())
    except ValueError as e:
        raise ValueError(f"BRANCH_STRUCTURE_MODE: {e}") from e
    if not structure_mode_needs_toxprint(sm):
        return None, dim, key_col
    generate = _branch_toxprint_generate_on_miss(cfg, sm)
    path = getattr(cfg, "BRANCH_TOXPRINT_FEATURES_PATH", None)
    lookup: Optional[Dict[str, np.ndarray]] = None
    if path is not None and str(path).strip() != "" and Path(path).is_file():
        lookup = load_branch_toxprint_features(path, dim, key_col)
        logging.info(
            "ToxPrint primary table: %s (%s keys) — used for train/val/test and as base for external",
            path,
            f"{len(lookup):,}",
        )
    elif not generate:
        raise ValueError(
            "BRANCH_TOXPRINT_FEATURES_PATH must point to a .npz or .csv when BRANCH_STRUCTURE_MODE uses "
            "ToxPrint and on-the-fly generation is disabled (set --set BRANCH_GENERATE_FINGERPRINTS=True "
            "or use --phase2-student-mode both for file + generate-on-miss)."
        )
    # Optional external cache: merge new keys only (does not override training table).
    ext_path = getattr(cfg, "EXTERNAL_TOXPRINT_FEATURES_PATH", None)
    if ext_path is not None and str(ext_path).strip() != "" and Path(ext_path).is_file():
        ext_lookup = load_branch_toxprint_features(ext_path, dim, key_col)
        if lookup is None:
            lookup = dict(ext_lookup)
            n_new = len(lookup)
        else:
            n_new = 0
            for k, v in ext_lookup.items():
                if k not in lookup:
                    lookup[k] = v
                    n_new += 1
        logging.info(
            "ToxPrint external cache merged from %s: +%s new keys (primary keys preserved)",
            ext_path,
            f"{n_new:,}",
        )
    return lookup, dim, key_col


def _branch_structure_mode(cfg, toxprint_loaded: bool) -> str:
    """Resolve effective student structure mode from ``BRANCH_STRUCTURE_MODE``."""
    raw_in = str(getattr(cfg, "BRANCH_STRUCTURE_MODE", "chemberta")).strip()
    try:
        raw = _normalize_branch_structure_mode(raw_in)
    except ValueError as e:
        raise ValueError(f"BRANCH_STRUCTURE_MODE={raw_in!r}: {e}") from e
    if raw == "chem_text":
        return "chem_text"
    generate = _branch_toxprint_generate_on_miss(cfg, raw)
    if structure_mode_needs_toxprint(raw) and not toxprint_loaded and not generate:
        logging.warning(
            "BRANCH_STRUCTURE_MODE=%r but ToxPrint features are not loaded — using 'chemberta' instead.",
            raw,
        )
        return "chemberta"
    return raw


def _warn_branch_toxprint_lookup_empty(
    toxprint_by_smiles: Optional[Dict[str, np.ndarray]], structure_mode_eff: str
) -> None:
    """Non-fatal: empty file parse yields zero vectors while structure mode still expects ToxPrint."""
    if toxprint_by_smiles is None or len(toxprint_by_smiles) > 0:
        return
    if structure_mode_eff in ("toxprint", "both", "both_morgan"):
        logging.warning(
            "ToxPrint lookup dict is empty but structure_mode(effective)=%r — every compound gets a zero "
            "descriptor unless on-the-fly generation is enabled; keep BRANCH_TOXPRINT_FEATURES_PATH on the "
            "Tox21/training fingerprint table (not an external-library shard) or enable generate-on-miss.",
            structure_mode_eff,
        )


def _warn_branch_toxprint_train_coverage(
    toxprint_by_smiles: Optional[Dict[str, np.ndarray]],
    pool_df: pd.DataFrame,
    cfg,
    structure_mode_eff: str,
) -> None:
    """Warn when the training ToxPrint file covers few pool SMILES (common if pointed at an external shard)."""
    if toxprint_by_smiles is None or not structure_mode_needs_toxprint(structure_mode_eff):
        return
    key_col = str(getattr(cfg, "BRANCH_TOXPRINT_KEY_COLUMN", "SMILES")).strip() or "SMILES"
    if key_col not in pool_df.columns:
        return
    keys = (
        pool_df[key_col]
        .dropna()
        .astype(str)
        .str.strip()
    )
    keys = keys[(keys.ne("")) & (~keys.str.lower().isin(["nan", "none"]))]
    uniq = keys.unique()
    if len(uniq) == 0:
        return
    n_hit = sum(1 for k in uniq if k in toxprint_by_smiles)
    frac = float(n_hit) / float(len(uniq))
    path = getattr(cfg, "BRANCH_TOXPRINT_FEATURES_PATH", None)
    generate = _branch_toxprint_generate_on_miss(cfg, structure_mode_eff)
    backend = str(getattr(cfg, "BRANCH_TOXPRINT_GENERATE_BACKEND", "auto")).strip().lower()
    if frac >= 0.95:
        logging.info(
            "ToxPrint training coverage: %s / %s unique %s (%.1f%%) hit BRANCH_TOXPRINT_FEATURES_PATH=%s",
            f"{n_hit:,}",
            f"{len(uniq):,}",
            key_col,
            100.0 * frac,
            path,
        )
        return
    msg = (
        f"ToxPrint training coverage only {n_hit:,}/{len(uniq):,} unique {key_col} "
        f"({100.0 * frac:.1f}%) in BRANCH_TOXPRINT_FEATURES_PATH={path}. "
        "Do not point this path at an external-library shard (e.g. DSSTox dump npz); "
        "use the Tox21/training smiles_toxprint.npz (or a merged table that includes training ids)."
    )
    if generate and backend != "file_only":
        logging.warning(
            "%s Missing ids will be generated on the fly (%s).",
            msg,
            backend,
        )
    else:
        logging.error(
            "%s Missing ids become zero vectors (generate-on-miss off or backend=file_only). "
            "Enable BRANCH_GENERATE_FINGERPRINTS / --phase2-student-mode both, or fix the ToxPrint file.",
            msg,
        )


def _toxprint_tensor_from_keys(
    keys: List[str],
    toxprint_lookup: Optional[Dict[str, np.ndarray]],
    toxprint_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Optional[torch.Tensor]:
    if toxprint_lookup is None:
        return None
    d = int(toxprint_dim)
    rows = []
    for key in keys:
        k = str(key).strip()
        v = toxprint_lookup.get(k) if k else None
        if v is None:
            rows.append(np.zeros(d, dtype=np.float32))
        else:
            a = np.asarray(v, dtype=np.float32).ravel()
            if a.size >= d:
                rows.append(a[:d].copy())
            else:
                z = np.zeros(d, dtype=np.float32)
                z[: a.size] = a
                rows.append(z)
    return torch.from_numpy(np.stack(rows, 0)).to(device=device, dtype=dtype)


class BranchProtocolDataset(mc.ProtocolSpecificDataset):
    def __init__(
        self,
        df,
        teacher_cls_df,
        protocol_to_idx,
        metadata_vocabs: Optional[Dict[str, Dict[str, int]]] = None,
        toxprint_by_smiles: Optional[Dict[str, np.ndarray]] = None,
        toxprint_dim: int = 729,
        toxprint_key_col: str = "SMILES",
        protocol_text_lookup: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    ):
        if not _has_branch_labels(df):
            df = add_branch_labels(df.copy())
        super().__init__(df, teacher_cls_df, protocol_to_idx, metadata_vocabs=metadata_vocabs)
        self.toxprint_by_smiles = toxprint_by_smiles
        self.toxprint_dim = int(toxprint_dim)
        self.toxprint_key_col = str(toxprint_key_col).strip() or "SMILES"
        self.protocol_text_lookup = protocol_text_lookup
        if self.toxprint_by_smiles is not None:
            col = self.toxprint_key_col
            if col not in self.df.columns:
                raise KeyError(
                    f"BRANCH_TOXPRINT_KEY_COLUMN={col!r} not in dataset dataframe columns {list(self.df.columns)}; "
                    "merge or add this id column to curve tables before constructing BranchProtocolDataset."
                )

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        row = self.df.iloc[idx]
        item["activity_label"] = torch.tensor(
            int(row.get("assay_positive_label", row["activity_label"])),
            dtype=torch.long,
        )
        item["mechanism_label"] = torch.tensor(int(row["mechanism_label"]), dtype=torch.long)
        item["branch_is_mech"] = torch.tensor(int(row.get("branch_is_mech", -1)), dtype=torch.long)
        _ml = int(row.get("mech3_label", row.get("mech4_label", row.get("mechanism_label", -1))))
        item["mech3_label"] = torch.tensor(_ml, dtype=torch.long)
        item["nonmech2_label"] = torch.tensor(
            int(row.get("nonmech2_label", row.get("tox2_label", -1))), dtype=torch.long
        )
        item["tox2_label"] = item["nonmech2_label"]  # compat alias
        item["cas"] = _branch_row_meta_str(row, ("CAS", "CASRN", "cas", "Cas"))
        item["sample_name"] = _branch_row_meta_str(
            row, ("Sample_name", "sample_name", "PREFERRED_NAME", "DTXSID", "SAMPLE_NAME")
        )
        if self.toxprint_by_smiles is not None:
            col = self.toxprint_key_col
            raw = row[col]
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                lookup_key = ""
            else:
                lookup_key = str(raw).strip()
            # Prefill from file lookup; collate overwrites via fingerprint resolver
            # (file hit or generate-on-miss) so incomplete tables do not leave silent zeros.
            vec = self.toxprint_by_smiles.get(lookup_key) if lookup_key else None
            slot = torch.zeros(self.toxprint_dim, dtype=torch.float32)
            if vec is not None:
                a = np.asarray(vec, dtype=np.float32).ravel()
                n = min(int(a.size), self.toxprint_dim)
                if n > 0:
                    slot[:n] = torch.from_numpy(a[:n].copy())
            item["toxprint"] = slot
        if self.protocol_text_lookup is not None:
            proto = str(row.get("Protocol_name", item.get("protocol_name", ""))).strip()
            ent = self.protocol_text_lookup.get(proto)
            if ent is not None:
                item["text_tokens"] = ent["tokens"].clone()
                item["text_valid_mask"] = ent["mask"].clone().bool()
        return item


def _branch_row_meta_str(row: pd.Series, keys: Tuple[str, ...]) -> str:
    for k in keys:
        if k in row.index and pd.notna(row[k]):
            s = str(row[k]).strip()
            if s and s.lower() not in ("nan", "none"):
                return s
    return ""


def largest_fragment_mol(mol):
    """Largest fragment by heavy-atom count; tolerate kekulize failures on some frags.

    ``GetMolFrags(..., sanitizeFrags=True)`` can raise ``KekulizeException`` on odd aromatic
    systems. We fall back to unsanitized fragments, then full or partial (no-kekulize) sanitize.
    """
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    frags = None
    try:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    except rdchem.MolSanitizeException:
        try:
            frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
        except Exception:
            return None
    if not frags:
        return None
    best = max(frags, key=lambda m: m.GetNumHeavyAtoms())
    if best.GetNumHeavyAtoms() == 0:
        return None
    try:
        Chem.SanitizeMol(best)
    except rdchem.MolSanitizeException:
        try:
            Chem.SanitizeMol(
                best,
                sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE,
            )
        except rdchem.MolSanitizeException:
            return None
    return best


def mol_has_only_allowed_atoms(mol, allowed_atoms=EXTERNAL_ALLOWED_ATOMS_DEFAULT):
    for atom in mol.GetAtoms():
        if atom.GetSymbol() not in allowed_atoms:
            return False
    return True


def filter_external_smiles_df(
    df: pd.DataFrame,
    *,
    mw_range=(50, 500),
    heavy_atom_range=(8, 45),
    allowed_atoms=EXTERNAL_ALLOWED_ATOMS_DEFAULT,
):
    """Largest-fragment canonical external filter with atom/MW/heavy-atom screen and dedup."""
    out_rows = []
    seen = set()
    stats = {
        "total": 0,
        "parse_fail": 0,
        "empty_after_fragment": 0,
        "disallowed_atoms": 0,
        "mw_fail": 0,
        "heavy_atom_fail": 0,
        "duplicate": 0,
        "kept": 0,
    }
    mw_lo, mw_hi = mw_range
    ha_lo, ha_hi = heavy_atom_range
    for _, row in df.iterrows():
        stats["total"] += 1
        smi_raw = row.get("SMILES")
        if smi_raw is None or str(smi_raw).strip() == "":
            stats["parse_fail"] += 1
            continue
        mol = Chem.MolFromSmiles(str(smi_raw))
        if mol is None:
            stats["parse_fail"] += 1
            continue
        mol = largest_fragment_mol(mol)
        if mol is None or mol.GetNumAtoms() == 0:
            stats["empty_after_fragment"] += 1
            continue
        if not mol_has_only_allowed_atoms(mol, allowed_atoms=allowed_atoms):
            stats["disallowed_atoms"] += 1
            continue
        try:
            mw = Descriptors.MolWt(mol)
        except Exception:
            stats["parse_fail"] += 1
            continue
        if not (mw_lo <= mw <= mw_hi):
            stats["mw_fail"] += 1
            continue
        ha = mol.GetNumHeavyAtoms()
        if not (ha_lo <= ha <= ha_hi):
            stats["heavy_atom_fail"] += 1
            continue
        try:
            can = Chem.MolToSmiles(mol, canonical=True)
        except Exception:
            stats["parse_fail"] += 1
            continue
        if can in seen:
            stats["duplicate"] += 1
            continue
        seen.add(can)
        r = row.copy()
        r["SMILES_ORIG"] = str(smi_raw).strip()
        r["SMILES"] = can
        out_rows.append(r)
    out = pd.DataFrame(out_rows).reset_index(drop=True)
    stats["kept"] = len(out)
    return out, stats


def load_and_filter_external(cfg):
    """Load external CSV and apply branch-owned chemistry-domain filter once before MC loop."""
    external_path = getattr(cfg, "EXTERNAL_DATA_PATH", None)
    if external_path is None or str(external_path).strip() == "":
        logging.warning("  EXTERNAL_DATA_PATH unset; external prediction disabled.")
        return None, None
    if not Path(external_path).exists():
        logging.warning("  External data not found: %s; external prediction disabled.", external_path)
        return None, None
    external_df = pd.read_csv(external_path, low_memory=False)
    for col in ["DTXSID", "PREFERRED_NAME", "CASRN", "SMILES"]:
        if col not in external_df.columns:
            logging.warning("  External CSV missing column %r; external prediction disabled.", col)
            return None, None
    external_df = external_df[external_df["SMILES"].notna()].copy()
    external_df["SMILES"] = external_df["SMILES"].astype(str).str.strip()
    external_df = external_df[external_df["SMILES"].str.len() > 0].copy()
    if len(external_df) == 0:
        logging.warning("  No valid SMILES in external data; external prediction disabled.")
        return None, None
    chemistry_on = bool(getattr(cfg, "EXTERNAL_CHEMISTRY_FILTER", True))
    if not chemistry_on:
        stats = {
            "total": int(len(external_df)),
            "kept": int(len(external_df)),
            "parse_fail": 0,
            "empty_after_fragment": 0,
            "disallowed_atoms": 0,
            "mw_fail": 0,
            "heavy_atom_fail": 0,
            "duplicate": 0,
        }
        logging.info(
            "  External SMILES filtering: OFF (EXTERNAL_CHEMISTRY_FILTER=False) — "
            "keeping all %s non-empty SMILES rows (no parse/atom/MW/heavy-atom/dedup screen).",
            f"{stats['kept']:,}",
        )
        return external_df.reset_index(drop=True), stats
    mw_range = tuple(getattr(cfg, "EXTERNAL_FILTER_MW", (50, 500)))
    heavy_range = tuple(getattr(cfg, "EXTERNAL_FILTER_HEAVY_ATOMS", (8, 45)))
    allowed_atoms = frozenset(getattr(cfg, "EXTERNAL_FILTER_ALLOWED_ATOMS", tuple(EXTERNAL_ALLOWED_ATOMS_DEFAULT)))
    external_df, stats = filter_external_smiles_df(
        external_df,
        mw_range=mw_range,
        heavy_atom_range=heavy_range,
        allowed_atoms=allowed_atoms,
    )
    logging.info(
        "  External SMILES filtering: total=%s kept=%s parse_fail=%s empty_after_fragment=%s "
        "disallowed_atoms=%s MW_fail=%s heavy_atom_fail=%s duplicate=%s",
        f"{stats['total']:,}",
        f"{stats['kept']:,}",
        f"{stats['parse_fail']:,}",
        f"{stats['empty_after_fragment']:,}",
        f"{stats['disallowed_atoms']:,}",
        f"{stats['mw_fail']:,}",
        f"{stats['heavy_atom_fail']:,}",
        f"{stats['duplicate']:,}",
    )
    if len(external_df) == 0:
        logging.warning("  No rows left after external chemistry filtering; external prediction disabled.")
        return None, None
    return external_df, stats


def build_tox21_pool_embedding_matrix(h_chem_cache, tox21_pool_smiles: List[str]) -> torch.Tensor:
    """Stack unique mean-pooled ChemBERTa embeddings for Tox21 pool SMILES into [N_pool, D]."""
    vecs = []
    seen = set()
    for smi in tox21_pool_smiles:
        key = str(smi).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        if key in h_chem_cache:
            vecs.append(mc.mean_from_cache_entry(h_chem_cache[key]))
    if not vecs:
        return torch.empty((0, 0), dtype=torch.float32)
    return torch.stack(vecs, dim=0)


def _full_pool_reference_smiles(full_pool_df: pd.DataFrame) -> List[str]:
    """Unique Tox21 SMILES from the deduplicated MC curve pool (actives + inactives)."""
    return sorted(set(full_pool_df["SMILES"].astype(str).str.strip()) - {""})


def compute_external_similarity_to_reference_smiles(
    external_df: pd.DataFrame,
    h_chem_cache,
    reference_smiles: List[str],
) -> pd.DataFrame:
    """Per external SMILES: max cosine similarity to mean-pooled ChemBERTa embeddings of ``reference_smiles``.

    For each external chemical, cosine similarity is computed against every reference Tox21 SMILES embedding;
    the **maximum** similarity is stored (nearest-neighbor in embedding space).

    Writes ``SIMILARITY_TO_MC_BALANCED_POOL`` (max cos sim) and ``DISTANCE_TO_MC_BALANCED_POOL`` (1 − max cos sim).
    """
    train_matrix = build_tox21_pool_embedding_matrix(h_chem_cache, reference_smiles)
    if train_matrix.numel() == 0:
        logging.warning("External similarity: empty reference embedding matrix; skipping similarity annotation.")
        out = external_df.copy()
        out["SIMILARITY_TO_MC_BALANCED_POOL"] = np.nan
        out["DISTANCE_TO_MC_BALANCED_POOL"] = np.nan
        return out
    train_norm = train_matrix / train_matrix.norm(dim=1, keepdim=True).clamp_min(1e-9)
    sims_out = []
    dists_out = []
    for smi in external_df["SMILES"].astype(str).tolist():
        key = str(smi).strip()
        emb = h_chem_cache.get(key)
        if emb is None:
            sims_out.append(float("nan"))
            dists_out.append(float("nan"))
            continue
        ext = mc.mean_from_cache_entry(emb)
        ext = ext / ext.norm().clamp_min(1e-9)
        sims = torch.mv(train_norm, ext)
        mx = float(sims.max().item())
        sims_out.append(mx)
        dists_out.append(float(1.0 - mx))
    out = external_df.copy()
    out["SIMILARITY_TO_MC_BALANCED_POOL"] = np.asarray(sims_out, dtype=np.float64)
    out["DISTANCE_TO_MC_BALANCED_POOL"] = np.asarray(dists_out, dtype=np.float64)
    return out



def _morgan_fp_from_smiles(smi: str, *, radius: int = 2, n_bits: int = 2048):
    """Return RDKit Morgan bit vector or None if SMILES fails."""
    mol = Chem.MolFromSmiles(str(smi).strip())
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, int(radius), nBits=int(n_bits))


def compute_external_morgan_similarity_to_reference_smiles(
    external_df: pd.DataFrame,
    reference_smiles: List[str],
    *,
    radius: int = 2,
    n_bits: int = 2048,
) -> pd.DataFrame:
    """Per external SMILES: max Morgan Tanimoto similarity to Tox21 ``reference_smiles``.

    Writes ``MAX_MORGAN_SIMILARITY_TO_TOX21`` (ECFP-like Morgan, default radius=2, 2048 bits).
    """
    out = external_df.copy()
    ref_fps = []
    n_ref_fail = 0
    for smi in reference_smiles:
        fp = _morgan_fp_from_smiles(smi, radius=radius, n_bits=n_bits)
        if fp is None:
            n_ref_fail += 1
            continue
        ref_fps.append(fp)
    if not ref_fps:
        logging.warning(
            "External Morgan similarity: no valid reference fingerprints (fail=%s); leaving NaN.",
            f"{n_ref_fail:,}",
        )
        out["MAX_MORGAN_SIMILARITY_TO_TOX21"] = np.nan
        return out

    sims_out = []
    n_ext_fail = 0
    for smi in out["SMILES"].astype(str).tolist():
        fp = _morgan_fp_from_smiles(smi, radius=radius, n_bits=n_bits)
        if fp is None:
            n_ext_fail += 1
            sims_out.append(float("nan"))
            continue
        sims = DataStructs.BulkTanimotoSimilarity(fp, ref_fps)
        sims_out.append(float(max(sims)) if sims else float("nan"))
    out["MAX_MORGAN_SIMILARITY_TO_TOX21"] = np.asarray(sims_out, dtype=np.float64)
    logging.info(
        "External Morgan similarity (radius=%s, nBits=%s): max Tanimoto vs %s Tox21 FPs "
        "(ref_parse_fail=%s, ext_parse_fail=%s) for %s externals.",
        radius,
        n_bits,
        f"{len(ref_fps):,}",
        f"{n_ref_fail:,}",
        f"{n_ext_fail:,}",
        f"{len(out):,}",
    )
    return out


def apply_external_similarity_filter(external_df: pd.DataFrame, cfg) -> pd.DataFrame:
    """Keep top similarity quantile if configured (uses ``SIMILARITY_TO_MC_BALANCED_POOL``)."""
    mode = getattr(cfg, "EXTERNAL_SIMILARITY_FILTER", None)
    if mode is None or str(mode).strip().lower() in ("", "none", "all", "off"):
        return external_df
    mode = str(mode).strip().lower()
    keep_frac_map = {"top_25pct": 0.25, "top_50pct": 0.50, "top_75pct": 0.75}
    if mode not in keep_frac_map:
        logging.warning("Unknown EXTERNAL_SIMILARITY_FILTER=%r; keeping all external chemicals.", mode)
        return external_df
    if "SIMILARITY_TO_MC_BALANCED_POOL" not in external_df.columns:
        logging.warning(
            "EXTERNAL_SIMILARITY_FILTER=%r requires column SIMILARITY_TO_MC_BALANCED_POOL "
            "(ChemBERTa cache + external similarity annotation); keeping all external chemicals.",
            mode,
        )
        return external_df
    d = external_df.copy()
    sim = pd.to_numeric(d["SIMILARITY_TO_MC_BALANCED_POOL"], errors="coerce")
    valid = sim.notna()
    if valid.sum() == 0:
        logging.warning("External similarity filter requested but all similarity values are NaN; keeping all.")
        return d
    keep_frac = keep_frac_map[mode]
    threshold = float(sim[valid].quantile(1.0 - keep_frac))
    keep = valid & (sim >= threshold)
    out = d.loc[keep].copy().reset_index(drop=True)
    logging.info(
        "External similarity filter %s: kept %s/%s chemicals (threshold SIMILARITY_TO_MC_BALANCED_POOL >= %.4f)",
        mode,
        f"{len(out):,}",
        f"{len(d):,}",
        threshold,
    )
    return out


def collate_branch(batch):
    out = {
        "smiles": [b["smiles"] for b in batch],
        "protocol_indices": torch.tensor([b["protocol_idx"] for b in batch], dtype=torch.long),
        "protocol_names": [b["protocol_name"] for b in batch],
        "cls_teacher": torch.stack([b["cls_teacher"] for b in batch]),
        "outcome_label": torch.stack([b["outcome_label"] for b in batch]),
        "activity_label": torch.stack([b["activity_label"] for b in batch]),
        "mechanism_label": torch.stack([b["mechanism_label"] for b in batch]),
        "branch_is_mech": torch.stack([b["branch_is_mech"] for b in batch]),
        "mech3_label": torch.stack([b["mech3_label"] for b in batch]),
        "nonmech2_label": torch.stack([b["nonmech2_label"] for b in batch]),
        "tox2_label": torch.stack([b["tox2_label"] for b in batch]),
        "ac50_log": torch.stack([b["ac50_log"] for b in batch]),
    }
    if "dr_tokens" in batch[0]:
        out["dr_tokens"] = torch.stack([b["dr_tokens"] for b in batch])
    if "dr_valid_mask" in batch[0]:
        out["dr_valid_mask"] = torch.stack([b["dr_valid_mask"] for b in batch])
    if "assay_meta_idxs" in batch[0]:
        out["assay_meta_idxs"] = torch.stack([b["assay_meta_idxs"] for b in batch])
    if "toxprint" in batch[0]:
        out["toxprint"] = torch.stack([b["toxprint"] for b in batch])
    if "text_tokens" in batch[0]:
        text_dim = int(batch[0]["text_tokens"].size(-1))
        max_l = max(int(b["text_tokens"].size(0)) for b in batch)
        B = len(batch)
        T_tokens = torch.zeros(B, max_l, text_dim, dtype=torch.float32)
        text_valid_mask = torch.zeros(B, max_l, dtype=torch.bool)
        for i, b in enumerate(batch):
            t = b["text_tokens"]
            m = b["text_valid_mask"]
            L = int(t.size(0))
            T_tokens[i, :L] = t
            text_valid_mask[i, :L] = m
        out["text_tokens"] = T_tokens
        out["text_valid_mask"] = text_valid_mask
    out["protocol_id"] = out["protocol_indices"]
    if "input_ids" in batch[0] and "attention_mask" in batch[0]:
        out["input_ids"] = torch.stack([b["input_ids"] for b in batch])
        out["attention_mask"] = torch.stack([b["attention_mask"] for b in batch])
    elif bool(getattr(ProtocolConfig, "BRANCH_COLLATE_TOKENIZE_SMILES", False)):
        tok = _lazy_branch_collate_tokenizer()
        enc = tok(
            out["smiles"],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
            return_attention_mask=True,
        )
        out["input_ids"] = enc["input_ids"]
        out["attention_mask"] = enc["attention_mask"]
    out["cas"] = [b.get("cas", "") for b in batch]
    out["sample_name"] = [b.get("sample_name", "") for b in batch]
    _attach_structure_fingerprints_to_batch(out, ProtocolConfig)
    return out


def _branch_num_train_workers(cfg) -> int:
    """Train / Phase2 / Phase2b DataLoaders. None → min(NUM_WORKERS, 8) to limit FD use across MC iters."""
    o = getattr(cfg, "BRANCH_DATALOADER_NUM_WORKERS", None)
    if o is not None:
        return max(0, int(o))
    return max(0, min(int(getattr(cfg, "NUM_WORKERS", 0)), 8))


def _branch_num_eval_workers(cfg) -> int:
    """Val/test loaders: default 0 avoids extra multiprocessing workers (reduces EMFILE on low ulimit systems)."""
    o = getattr(cfg, "BRANCH_EVAL_NUM_WORKERS", None)
    if o is not None:
        return max(0, int(o))
    return 0


def _branch_dl_kwargs(cfg, *, train: bool) -> dict:
    nw = _branch_num_train_workers(cfg) if train else _branch_num_eval_workers(cfg)
    kw = {"num_workers": nw, "pin_memory": bool(getattr(cfg, "PIN_MEMORY", False))}
    if nw > 0:
        kw["persistent_workers"] = bool(getattr(cfg, "PERSISTENT_WORKERS", False)) if train else False
        kw["prefetch_factor"] = int(getattr(cfg, "PREFETCH_FACTOR", 2))
    return kw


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


def _release_branch_dataloaders(*loaders) -> None:
    for ld in loaders:
        _shutdown_dataloader_workers(ld)
    gc.collect()


def _normalize_branch_feature_fusion(raw: object) -> str:
    """Map config/CLI to ``concat`` | ``film``."""
    x = str(raw or "concat").strip().lower().replace("-", "_")
    if x in ("concat", "concatenate", "cat", "mlp_concat"):
        return "concat"
    if x in ("film", "fi_lm", "feature_wise_linear_modulation"):
        return "film"
    raise ValueError(
        f"Invalid BRANCH_FEATURE_FUSION {raw!r}; expected 'concat' or 'film'."
    )


class BranchMeanPoolStudent(mc.ProtocolSpecificStudentModel):
    """Mean-pool ChemBERTa ± ToxPrint ± Morgan → ``cls_dim`` structure embedding, then fuse with protocol.

    ``structure_mode``: ``chemberta``, ``toxprint``, ``both`` (Chem+ToxPrint), ``both_morgan``
    (Chem+ToxPrint+Morgan).

    ``feature_fusion``:
      - ``concat`` (default): MLP on concatenated streams (Chem⊕ToxPrint; z_struct⊕protocol side)
      - ``film``: FiLM for Chem⊕ToxPrint(/Morgan) only; protocol side always concat (z_struct⊕protocol_emb)
    """

    def __init__(
        self,
        chem_model_name,
        num_protocols,
        cls_dim=768,
        hidden_dim=512,
        dropout=0.1,
        num_dr_tokens: int = 15,
        dr_token_dim: Optional[int] = None,
        freeze_chemberta=True,
        unfreeze_top_n=0,
        use_cls_concat_teacher=False,
        assay_metadata_vocab_sizes: Optional[Dict[str, int]] = None,
        structure_mode: str = "chemberta",
        toxprint_dim: int = 729,
        morgan_n_bits: int = 2048,
        feature_fusion: str = "concat",
    ):
        super().__init__(
            chem_model_name, num_protocols, cls_dim=cls_dim, hidden_dim=hidden_dim, dropout=dropout,
            freeze_chemberta=freeze_chemberta, unfreeze_top_n=unfreeze_top_n, use_cls_concat_teacher=use_cls_concat_teacher,
            assay_metadata_vocab_sizes=assay_metadata_vocab_sizes,
        )
        chem_dim = int(self.chemberta.config.hidden_size)
        sm = str(structure_mode).strip().lower()
        if sm not in ("chemberta", "toxprint", "both", "both_morgan"):
            raise ValueError(
                f"structure_mode must be 'chemberta', 'toxprint', 'both', or 'both_morgan', got {sm!r}"
            )
        fusion = _normalize_branch_feature_fusion(feature_fusion)
        self.structure_mode = sm
        self.feature_fusion = fusion
        self.toxprint_dim = int(toxprint_dim)
        self.morgan_n_bits = int(morgan_n_bits)

        if sm in ("chemberta", "both", "both_morgan"):
            self.chem_structure_proj = nn.Linear(chem_dim, cls_dim)
        else:
            self.chem_structure_proj = None

        if sm in ("toxprint", "both", "both_morgan"):
            self.toxprint_proj = nn.Sequential(
                nn.Linear(self.toxprint_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, cls_dim),
            )
        else:
            self.toxprint_proj = None

        if sm == "both_morgan":
            self.morgan_proj = nn.Sequential(
                nn.Linear(self.morgan_n_bits, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, cls_dim),
            )
        else:
            self.morgan_proj = None

        self.structure_fusion = None
        self.structure_film_tox = None
        self.structure_film_morgan = None
        if sm == "both":
            if fusion == "film":
                self.structure_film_tox = mc.FeatureFiLM(cls_dim, cls_dim, hidden_dim=hidden_dim, dropout=dropout)
            else:
                self.structure_fusion = nn.Sequential(
                    nn.Linear(cls_dim * 2, cls_dim),
                    nn.LayerNorm(cls_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )
        elif sm == "both_morgan":
            if fusion == "film":
                self.structure_film_tox = mc.FeatureFiLM(cls_dim, cls_dim, hidden_dim=hidden_dim, dropout=dropout)
                self.structure_film_morgan = mc.FeatureFiLM(cls_dim, cls_dim, hidden_dim=hidden_dim, dropout=dropout)
            else:
                self.structure_fusion = nn.Sequential(
                    nn.Linear(cls_dim * 3, cls_dim),
                    nn.LayerNorm(cls_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                )

        del self.cls_projector
        # Protocol / assay side always concatenates with z_struct (FiLM is Chem⊕ToxPrint only).
        self.cls_projector = nn.Sequential(
            nn.Linear(cls_dim + chem_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, cls_dim),
        )

        for attr in ("outcome_head", "activity_head"):
            if hasattr(self, attr):
                delattr(self, attr)
        self.mech_projector = nn.Sequential(
            nn.Linear(cls_dim, cls_dim),
            nn.LayerNorm(cls_dim),
            nn.ReLU(),
        )
        self.mechanism_head = nn.Sequential(
            nn.Linear(cls_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 3),
        )
        self.nonmech_head = nn.Sequential(
            nn.Linear(cls_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 2),
        )
        self.num_dr_tokens = int(num_dr_tokens)
        self.dr_token_dim = int(dr_token_dim) if dr_token_dim is not None else int(cls_dim)
        self.dr_queries = nn.Parameter(torch.randn(self.num_dr_tokens, hidden_dim) * 0.02)
        self.dr_cond_proj = nn.Linear(cls_dim, hidden_dim)
        self.dr_decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.dr_token_dim),
        )
        self.curve_proj = nn.Sequential(
            nn.Linear(cls_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.dr_token_dim),
        )

    def _mean_pool_h_chem_from_token_tensors(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        dev = input_ids.device
        input_ids = input_ids.to(dev)
        attention_mask = attention_mask.to(dev)
        if self.freeze_chemberta:
            with torch.no_grad():
                chem_out = self.chemberta(input_ids=input_ids, attention_mask=attention_mask)
        else:
            chem_out = self.chemberta(input_ids=input_ids, attention_mask=attention_mask)
        mask_expanded = attention_mask.unsqueeze(-1).expand(chem_out.last_hidden_state.size()).float()
        sum_embeddings = torch.sum(chem_out.last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(attention_mask.sum(dim=1, keepdim=True), min=1e-9).float()
        return sum_embeddings / sum_mask

    def _zeros_toxprint(self, batch_size: int, device, dtype) -> torch.Tensor:
        return torch.zeros(batch_size, self.toxprint_dim, device=device, dtype=dtype)

    def _zeros_morgan(self, batch_size: int, device, dtype) -> torch.Tensor:
        return torch.zeros(batch_size, self.morgan_n_bits, device=device, dtype=dtype)

    def _encode_structure(
        self,
        h_chem: torch.Tensor,
        toxprint_vec: Optional[torch.Tensor],
        morgan_vec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mode = self.structure_mode
        if mode == "chemberta":
            return self.chem_structure_proj(h_chem)
        if mode == "toxprint":
            if toxprint_vec is None:
                toxprint_vec = self._zeros_toxprint(h_chem.size(0), h_chem.device, h_chem.dtype)
            return self.toxprint_proj(toxprint_vec.float())
        if mode == "both":
            if toxprint_vec is None:
                toxprint_vec = self._zeros_toxprint(h_chem.size(0), h_chem.device, h_chem.dtype)
            a = self.chem_structure_proj(h_chem)
            b = self.toxprint_proj(toxprint_vec.float())
            if self.feature_fusion == "film":
                return self.structure_film_tox(a, b)
            return self.structure_fusion(torch.cat([a, b], dim=-1))
        if toxprint_vec is None:
            toxprint_vec = self._zeros_toxprint(h_chem.size(0), h_chem.device, h_chem.dtype)
        if morgan_vec is None:
            morgan_vec = self._zeros_morgan(h_chem.size(0), h_chem.device, h_chem.dtype)
        a = self.chem_structure_proj(h_chem)
        b = self.toxprint_proj(toxprint_vec.float())
        c = self.morgan_proj(morgan_vec.float())
        if self.feature_fusion == "film":
            return self.structure_film_morgan(self.structure_film_tox(a, b), c)
        return self.structure_fusion(torch.cat([a, b, c], dim=-1))

    def _fuse_z(
        self,
        h_chem: torch.Tensor,
        protocol_idx: torch.Tensor,
        assay_meta_idxs,
        toxprint_vec: Optional[torch.Tensor],
        morgan_vec: Optional[torch.Tensor] = None,
    ):
        z_struct = self._encode_structure(h_chem, toxprint_vec, morgan_vec)
        e_side = self._encode_assay_side(protocol_idx, assay_meta_idxs)
        joint = torch.cat([z_struct, e_side], dim=-1)
        return self.cls_projector(joint)

    def _chem_stub_for_fuse(self, protocol_idx: torch.Tensor) -> torch.Tensor:
        """(B, chem_dim) zeros — batch/device/dtype for :meth:`_encode_structure` in ``toxprint`` mode (ChemBERTa unused)."""
        b = int(protocol_idx.size(0))
        w = self.protocol_emb.weight
        return torch.zeros((b, w.size(1)), device=protocol_idx.device, dtype=w.dtype)

    def encode_cls_toxprint_only(
        self,
        protocol_idx: torch.Tensor,
        assay_meta_idxs: Optional[torch.Tensor] = None,
        toxprint_vec: Optional[torch.Tensor] = None,
        morgan_vec: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """``structure_mode=='toxprint'``: fuse ToxPrint + assay side without running ChemBERTa."""
        return self._fuse_z(
            self._chem_stub_for_fuse(protocol_idx), protocol_idx, assay_meta_idxs, toxprint_vec, morgan_vec
        )

    def encode_cls(
        self,
        smiles_list,
        protocol_idx,
        assay_meta_idxs: Optional[torch.Tensor] = None,
        toxprint_vec: Optional[torch.Tensor] = None,
        morgan_vec: Optional[torch.Tensor] = None,
    ):
        if self.structure_mode == "toxprint":
            return self.encode_cls_toxprint_only(protocol_idx, assay_meta_idxs, toxprint_vec, morgan_vec)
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
        h_chem = self._mean_pool_h_chem_from_token_tensors(tokens["input_ids"], tokens["attention_mask"])
        return self._fuse_z(h_chem, protocol_idx, assay_meta_idxs, toxprint_vec, morgan_vec)

    def encode_cls_from_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        protocol_idx: torch.Tensor,
        assay_meta_idxs: Optional[torch.Tensor] = None,
        toxprint_vec: Optional[torch.Tensor] = None,
        morgan_vec: Optional[torch.Tensor] = None,
    ):
        if self.structure_mode == "toxprint":
            return self.encode_cls_toxprint_only(protocol_idx, assay_meta_idxs, toxprint_vec, morgan_vec)
        input_ids = input_ids.to(protocol_idx.device)
        attention_mask = attention_mask.to(protocol_idx.device)
        h_chem = self._mean_pool_h_chem_from_token_tensors(input_ids, attention_mask)
        return self._fuse_z(h_chem, protocol_idx, assay_meta_idxs, toxprint_vec, morgan_vec)

    def encode_cls_from_chem(
        self,
        h_chem_batch,
        protocol_idx,
        assay_meta_idxs: Optional[torch.Tensor] = None,
        toxprint_vec: Optional[torch.Tensor] = None,
        morgan_vec: Optional[torch.Tensor] = None,
    ):
        if self.structure_mode == "toxprint":
            return self.encode_cls_toxprint_only(protocol_idx, assay_meta_idxs, toxprint_vec, morgan_vec)
        return self._fuse_z(h_chem_batch, protocol_idx, assay_meta_idxs, toxprint_vec, morgan_vec)

    def forward(
        self,
        smiles_list,
        protocol_idx,
        h_chem_cache=None,
        assay_meta_idxs: Optional[torch.Tensor] = None,
        toxprint_vec: Optional[torch.Tensor] = None,
        morgan_vec: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **_,
    ):
        if isinstance(smiles_list, str):
            smiles_list = [smiles_list]
        if self.structure_mode == "toxprint":
            z_student = self.encode_cls_toxprint_only(protocol_idx, assay_meta_idxs, toxprint_vec, morgan_vec)
        elif h_chem_cache is not None:
            _, _, h_chem_batch = mc.get_batch_embeddings_from_cache(h_chem_cache, smiles_list, protocol_idx.device)
            z_student = self.encode_cls_from_chem(
                h_chem_batch, protocol_idx, assay_meta_idxs=assay_meta_idxs,
                toxprint_vec=toxprint_vec, morgan_vec=morgan_vec,
            )
        elif input_ids is not None and attention_mask is not None:
            z_student = self.encode_cls_from_tokens(
                input_ids, attention_mask, protocol_idx, assay_meta_idxs=assay_meta_idxs,
                toxprint_vec=toxprint_vec, morgan_vec=morgan_vec,
            )
        else:
            z_student = self.encode_cls(
                smiles_list, protocol_idx, assay_meta_idxs=assay_meta_idxs,
                toxprint_vec=toxprint_vec, morgan_vec=morgan_vec,
            )
        z_mech = self.mech_projector(z_student)
        mechanism_logits = self.mechanism_head(z_mech)
        nonmech_logits = self.nonmech_head(z_student)
        ac50_pred = self.head_ac50(z_student).squeeze(-1)
        B = z_student.size(0)
        cond = self.dr_cond_proj(z_student).unsqueeze(1)
        queries = self.dr_queries.unsqueeze(0).expand(B, -1, -1)
        pseudo_dr_tokens = self.dr_decoder(queries + cond)
        curve_latent = self.curve_proj(z_student)
        return mechanism_logits, nonmech_logits, ac50_pred, z_student, pseudo_dr_tokens, curve_latent


class BranchChemTextFusionModel(nn.Module):
    """Deployable student: ChemBERTa token grid × protocol text tokens → cross-attn fuse → branch heads.

    Phase 1 (optional): distill fused z toward bi/CLS teacher; Phase 2: branch CE on mechanism / non-mech heads.
    """

    structure_mode = "chem_text"

    def __init__(
        self,
        chem_model_name: str,
        *,
        chem_dim: int,
        text_dim: int,
        text_max_len: int,
        cls_dim: int = 768,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        freeze_chemberta: bool = True,
        unfreeze_top_n: int = 0,
    ):
        super().__init__()
        self._unfreeze_top_n = int(unfreeze_top_n) if unfreeze_top_n else 0
        self.tokenizer, self.chemberta = load_chemberta_pair(chem_model_name)
        self._apply_chemberta_freeze(freeze_chemberta)
        self.backbone = mc.BidirectionalCrossAttnTeacher(
            chem_dim=int(chem_dim),
            dr_dim=int(text_dim),
            dr_len=int(text_max_len),
            cls_dim=int(cls_dim),
            hidden_dim=int(hidden_dim),
            num_heads=8,
            dropout=float(dropout),
            with_outcome_heads=False,
        )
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
        self.head_ac50 = nn.Linear(cls_dim, 1)

    def _apply_chemberta_freeze(self, freeze, unfreeze_top_n=None):
        n = (unfreeze_top_n if unfreeze_top_n is not None else self._unfreeze_top_n) or 0
        for p in self.chemberta.parameters():
            p.requires_grad = False
        if freeze:
            self.freeze_chemberta = True
            self.chemberta.eval()
        else:
            self.freeze_chemberta = False
            if n > 0 and hasattr(self.chemberta, "encoder") and hasattr(self.chemberta.encoder, "layer"):
                for layer in self.chemberta.encoder.layer[-n:]:
                    for p in layer.parameters():
                        p.requires_grad = True
            else:
                for p in self.chemberta.parameters():
                    p.requires_grad = True
            self.chemberta.train()

    def set_chemberta_freeze(self, freeze: bool) -> None:
        self._apply_chemberta_freeze(freeze)

    def _encode_chem_tokens(
        self,
        smiles_list,
        *,
        h_chem_cache=None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(smiles_list, str):
            smiles_list = [smiles_list]
        device = next(self.parameters()).device
        if h_chem_cache is not None:
            C_tokens, c_padding_mask, _ = mc.get_batch_embeddings_from_cache(
                h_chem_cache, smiles_list, device
            )
            if C_tokens is None:
                raise RuntimeError(
                    "CHEMBERTA_EMBEDDING_CACHE=mean stores only the pooled vector. "
                    "Token-level students (chem_text) need --set CHEMBERTA_EMBEDDING_CACHE=tokens."
                )
            return C_tokens, c_padding_mask
        if input_ids is not None and attention_mask is not None:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
        else:
            tokens = self.tokenizer(
                [s.strip() for s in smiles_list],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
                return_attention_mask=True,
            ).to(device)
            input_ids = tokens["input_ids"]
            attention_mask = tokens["attention_mask"]
        if self.freeze_chemberta:
            with torch.no_grad():
                chem_out = self.chemberta(input_ids=input_ids, attention_mask=attention_mask)
        else:
            chem_out = self.chemberta(input_ids=input_ids, attention_mask=attention_mask)
        return chem_out.last_hidden_state, ~attention_mask.bool()

    def encode_z(
        self,
        smiles_list,
        *,
        h_chem_cache=None,
        text_tokens: Optional[torch.Tensor] = None,
        text_valid_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        assay_meta_idxs: Optional[torch.Tensor] = None,
        **_,
    ) -> torch.Tensor:
        del assay_meta_idxs
        if text_tokens is None:
            raise ValueError("BranchChemTextFusionModel.encode_z requires text_tokens in the batch.")
        C_tokens, c_padding_mask = self._encode_chem_tokens(
            smiles_list,
            h_chem_cache=h_chem_cache,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        return self.backbone(
            C_tokens,
            text_tokens,
            dr_valid_mask=text_valid_mask,
            c_padding_mask=c_padding_mask,
        )

    def forward(
        self,
        smiles_list,
        protocol_idx: torch.Tensor,
        h_chem_cache=None,
        assay_meta_idxs: Optional[torch.Tensor] = None,
        text_tokens: Optional[torch.Tensor] = None,
        text_valid_mask: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **_,
    ):
        del assay_meta_idxs
        z_student = self.encode_z(
            smiles_list,
            h_chem_cache=h_chem_cache,
            text_tokens=text_tokens,
            text_valid_mask=text_valid_mask,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        z_mech = self.mech_projector(z_student)
        mechanism_logits = self.mechanism_head(z_mech)
        nonmech_logits = self.nonmech_head(z_student)
        ac50_pred = self.head_ac50(z_student).squeeze(-1)
        B = z_student.size(0)
        pseudo_dr_tokens = torch.zeros(B, 1, z_student.size(-1), device=z_student.device, dtype=z_student.dtype)
        curve_latent = torch.zeros_like(z_student)
        return mechanism_logits, nonmech_logits, ac50_pred, z_student, pseudo_dr_tokens, curve_latent


class _DistillForwardWrapper(nn.Module):
    def __init__(self, student: nn.Module):
        super().__init__()
        self.student = student

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            # Must use ``self.student`` (via nn.Module's __getattribute__), not
            # ``object.__getattribute__(self, "student")``: the submodule lives in ``_modules``,
            # so raw object.__getattribute__ fails and breaks Phase 1 (e.g. ``freeze_chemberta``).
            return getattr(self.student, name)

    def forward(
        self,
        smiles_list,
        protocol_idx,
        h_chem_cache=None,
        assay_meta_idxs: Optional[torch.Tensor] = None,
        toxprint_vec: Optional[torch.Tensor] = None,
        morgan_vec: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        text_tokens: Optional[torch.Tensor] = None,
        text_valid_mask: Optional[torch.Tensor] = None,
        **extra,
    ):
        del extra
        student_kw = dict(
            h_chem_cache=h_chem_cache,
            assay_meta_idxs=assay_meta_idxs,
            toxprint_vec=toxprint_vec,
            morgan_vec=morgan_vec,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        # BranchMeanPoolStudent ignores protocol text; only BranchChemTextFusionModel uses these.
        if text_tokens is not None:
            student_kw["text_tokens"] = text_tokens
        if text_valid_mask is not None:
            student_kw["text_valid_mask"] = text_valid_mask
        mech_l, _, ac50_pred, z, pseudo_dr_tokens, curve_latent = self.student.forward(
            smiles_list,
            protocol_idx,
            **student_kw,
        )
        return mech_l, ac50_pred, z, pseudo_dr_tokens, curve_latent

    def set_chemberta_freeze(self, freeze):
        self.student.set_chemberta_freeze(freeze)


def log_pair_level_chem_protocol_pair_counts(df: pd.DataFrame, label: str) -> None:
    """Log counts of (SMILES, Protocol_name) rows by flat outcome / branch activity & mechanism.

    Expects ``outcome_label`` (0=inactive, 1–3=mechanism, -1=unknown). One row per pair.
    """
    if df is None or len(df) == 0:
        logging.info("Pair-level counts — %s: empty dataframe", label)
        return
    if "outcome_label" not in df.columns:
        logging.warning("log_pair_level_chem_protocol_pair_counts: missing outcome_label; skip (%s)", label)
        return
    ol = pd.to_numeric(df["outcome_label"], errors="coerce").fillna(-1).astype(int)
    n = len(df)
    n_inactive = int((ol == 0).sum())
    n_active = int(((ol >= 1) & (ol <= 3)).sum())
    n_agonist = int((ol == 1).sum())
    n_antag = int((ol == 2).sum())
    n_cyto = int((ol == 3).sum())
    n_unk = int((ol == -1).sum())
    logging.info("Pair-level (SMILES, Protocol_name) counts — %s | total pairs = %s", label, f"{n:,}")
    logging.info("  activity 0 (inactive): count = %s", f"{n_inactive:,}")
    logging.info("  activity 1 (active):   count = %s", f"{n_active:,}")
    logging.info("  mechanism 0 (agonist):    count = %s", f"{n_agonist:,}")
    logging.info("  mechanism 1 (antagonist): count = %s", f"{n_antag:,}")
    logging.info("  flat outcome 3 (cytotoxic): count = %s", f"{n_cyto:,}")
    if n_unk:
        if "activity_label_cc2" in df.columns:
            logging.info(
                "  outcome_label -1 (unknown flat): count = %s "
                "(MC balancing uses activity_label_cc2 / branch rules; unknown outcome alone does not exclude a row)",
                f"{n_unk:,}",
            )
        else:
            logging.info(
                "  outcome_label -1 (unknown): count = %s "
                "(excluded from MC balanced pool when activity_label_cc2 is absent — fallback uses outcome_label only)",
                f"{n_unk:,}",
            )
        if "activity_label_cc2" in df.columns:
            a_cc2 = pd.to_numeric(df["activity_label_cc2"], errors="coerce").fillna(-1).astype(int)
            unk = ol == -1
            cc2_inactive = int((unk & (a_cc2 == 0)).sum())
            cc2_active = int((unk & (a_cc2 == 1)).sum())
            cc2_unknown = int((unk & (a_cc2 == -1)).sum())
            logging.info(
                "  outcome=-1 CC2 recovery: inactive=%s active=%s still_unknown=%s",
                f"{cc2_inactive:,}",
                f"{cc2_active:,}",
                f"{cc2_unknown:,}",
            )


def compute_branch_weights(train_df: pd.DataFrame, max_w: float = 10.0):
    device = ProtocolConfig.DEVICE
    branch = train_df["branch_is_mech"].astype(int) if "branch_is_mech" in train_df.columns else pd.Series(
        [-1] * len(train_df), index=train_df.index
    )
    if "mech3_label" in train_df.columns:
        mech = train_df["mech3_label"].astype(int)
    elif "mech4_label" in train_df.columns:
        mech = train_df["mech4_label"].astype(int)
    else:
        mech = train_df["mechanism_label"].astype(int)
    mask_m = (branch == 1) & (mech >= 0)
    counts_m = mech[mask_m].value_counts()
    w_m = torch.zeros(3, dtype=torch.float32)
    present_m = []
    for k in range(3):
        c = int(counts_m.get(k, 0))
        if c <= 0:
            # Absent class: weight 0 (do NOT pretend count=1).
            w_m[k] = 0.0
            continue
        w_m[k] = float(c) ** (-0.5)
        present_m.append(k)
    if present_m:
        mean_w = w_m[present_m].mean().clamp(min=1e-9)
        w_m[present_m] = w_m[present_m] / mean_w
        w_m = torch.clamp(w_m, max=max_w)
    logging.info("  Branch class weights (mechanism branch, 3-class):")
    for k in range(3):
        name = MECH3_CLASS_NAMES[k]
        logging.info(f"    mech {k} ({name}): count={int(counts_m.get(k, 0)):6d}  weight={w_m[k]:.4f}")
    nonmech = train_df["nonmech2_label"].astype(int) if "nonmech2_label" in train_df.columns else (
        train_df["tox2_label"].astype(int)
        if "tox2_label" in train_df.columns
        else pd.Series([-1] * len(train_df), index=train_df.index, dtype=int)
    )
    mask_nonmech = (branch == 0) & (nonmech >= 0)
    counts_nonmech = nonmech[mask_nonmech].value_counts()
    w_nonmech = torch.zeros(2, dtype=torch.float32)
    present_nm = []
    for k in range(2):
        c = int(counts_nonmech.get(k, 0))
        if c <= 0:
            w_nonmech[k] = 0.0
            continue
        w_nonmech[k] = float(c) ** (-0.5)
        present_nm.append(k)
    if present_nm:
        mean_nm = w_nonmech[present_nm].mean().clamp(min=1e-9)
        w_nonmech[present_nm] = w_nonmech[present_nm] / mean_nm
        w_nonmech = torch.clamp(w_nonmech, max=max_w)
    else:
        w_nonmech = torch.ones(2, dtype=torch.float32)
    logging.info("  Branch class weights (non-mechanism: 0=active, 1=inactive):")
    for k in range(2):
        logging.info(f"    nonmech {k}: count={int(counts_nonmech.get(k, 0)):6d}  weight={w_nonmech[k]:.4f}")
    return w_m.to(device), w_nonmech.to(device)


_LOGGED_PROTOCOL_BRANCH_ROUTING = False


def log_protocol_branch_routing_once(full_pool_df: pd.DataFrame) -> None:
    """Log each ``Protocol_name`` once per process by ``branch_is_mech`` (Mode → branch from ``add_branch_labels``)."""
    global _LOGGED_PROTOCOL_BRANCH_ROUTING
    if _LOGGED_PROTOCOL_BRANCH_ROUTING:
        return
    if full_pool_df is None or len(full_pool_df) == 0 or "Protocol_name" not in full_pool_df.columns:
        return
    d = full_pool_df if "branch_is_mech" in full_pool_df.columns else add_branch_labels(full_pool_df.copy())
    if "branch_is_mech" not in d.columns:
        return
    mech, nonmech, unk = [], [], []
    for proto, sub in d.groupby("Protocol_name", sort=False):
        br = pd.to_numeric(sub["branch_is_mech"], errors="coerce").fillna(-1).astype(int)
        u = set(br.unique().tolist())
        u.discard(-1)
        if len(u) > 1:
            logging.warning(
                "Protocol %r has inconsistent branch_is_mech across rows (%s); using first row for routing list.",
                proto,
                sorted(br.unique().tolist()),
            )
        b = int(br.iloc[0])
        if b == 1:
            mech.append(str(proto))
        elif b == 0:
            nonmech.append(str(proto))
        else:
            unk.append(str(proto))
    mech.sort()
    nonmech.sort()
    unk.sort()
    logging.info(
        "Branch routing by protocol (Mode → mechanism vs non-mechanism); listed once per run — "
        "mechanism=%s, non-mechanism=%s, unknown=%s",
        f"{len(mech):,}",
        f"{len(nonmech):,}",
        f"{len(unk):,}",
    )

    def _lines(title: str, names: List[str], per_line: int = 8) -> None:
        if not names:
            logging.info("  %s: (none)", title)
            return
        for i in range(0, len(names), per_line):
            chunk = names[i : i + per_line]
            if i == 0:
                logging.info("  %s: %s", title, " | ".join(chunk))
            else:
                logging.info("    %s", " | ".join(chunk))

    _lines("mechanism branch protocols", mech)
    _lines("non-mechanism branch protocols", nonmech)
    if unk:
        _lines("unknown branch (Mode missing or not in MECH/NONMECH sets)", unk)
    _LOGGED_PROTOCOL_BRANCH_ROUTING = True


def log_branch_label_counts(df: pd.DataFrame, label: str) -> None:
    """Log class counts for binary activity label (MC) and branch-specific labels."""
    if df is None or len(df) == 0:
        logging.info("Branch label counts — %s: empty dataframe", label)
        return
    d = df if _has_branch_labels(df) else add_branch_labels(df.copy())
    act = d["assay_positive_label"].astype(int).values if "assay_positive_label" in d.columns else d["activity_label"].astype(int).values
    br = d["branch_is_mech"].astype(int).values if "branch_is_mech" in d.columns else np.full(len(d), -1, dtype=np.int64)
    m3 = (
        d["mech3_label"].astype(int).values
        if "mech3_label" in d.columns
        else d["mech4_label"].astype(int).values
        if "mech4_label" in d.columns
        else d["mechanism_label"].astype(int).values
    )
    n2 = d["nonmech2_label"].astype(int).values if "nonmech2_label" in d.columns else (
        d["tox2_label"].astype(int).values if "tox2_label" in d.columns else np.full(len(d), -1, dtype=np.int64)
    )

    logging.info("Branch label counts — %s | total rows=%s", label, f"{len(d):,}")
    logging.info(
        "  binary activity (assay_positive_label): inactive=%s active=%s unknown=%s",
        f"{int((act == 0).sum()):,}",
        f"{int((act == 1).sum()):,}",
        f"{int((act == -1).sum()):,}",
    )
    logging.info(
        "  branch routing (row counts): mechanism=%s non-mechanism=%s unknown=%s",
        f"{int((br == 1).sum()):,}",
        f"{int((br == 0).sum()):,}",
        f"{int((br == -1).sum()):,}",
    )
    mm = (br == 1) & (act == 1)
    logging.info(
        "  mechanism branch (assay-positive rows): agonist=%s antagonist=%s inactive(mech)=%s unlabeled=%s",
        f"{int((m3[mm] == 0).sum()):,}",
        f"{int((m3[mm] == 1).sum()):,}",
        f"{int((m3[mm] == 2).sum()):,}",
        f"{int((m3[mm] == -1).sum()):,}",
    )
    nm = br == 0
    logging.info(
        "  non-mechanism branch: inactive(1)=%s active(0)=%s unlabeled(-1)=%s",
        f"{int((n2[nm] == NONMECH_CLASS_INACTIVE).sum()):,}",
        f"{int((n2[nm] == NONMECH_CLASS_ACTIVE).sum()):,}",
        f"{int((n2[nm] == -1).sum()):,}",
    )


def _set_head_ac50_requires_grad(model_module: nn.Module, requires_grad: bool) -> None:
    for name, p in model_module.named_parameters():
        if "head_ac50" in name:
            p.requires_grad = requires_grad


def _branch_phase2_chemberta_mode(cfg) -> str:
    """Resolve Phase 2 ChemBERTa policy: always frozen or trainable from epoch 0."""
    raw = getattr(cfg, "BRANCH_PHASE2_FREEZE_CHEMBERTA", getattr(cfg, "FREEZE_CHEMBERTA_OUTCOME", False))
    if isinstance(raw, bool):
        return "always" if raw else "never"
    key = str(raw).strip().lower()
    if key in ("true", "yes", "1", "always", "freeze", "frozen"):
        return "always"
    if key in ("false", "no", "0", "never", "unfreeze", "train"):
        return "never"
    raise ValueError(
        "BRANCH_PHASE2_FREEZE_CHEMBERTA must be True/False, 'always', or 'never'; "
        f"got {raw!r}"
    )


def _branch_phase2_freeze_chemberta_for_epoch(cfg, epoch: int) -> bool:
    mode = _branch_phase2_chemberta_mode(cfg)
    if mode == "always":
        return True
    if mode == "never":
        return False
    return False


def _branch_phase2_chemberta_frozen_all(cfg) -> bool:
    if bool(getattr(cfg, "BRANCH_PHASE2_FREEZE_SHARED_TRUNK", False)):
        return True
    mode = _branch_phase2_chemberta_mode(cfg)
    return mode == "always"


def _branch_can_reuse_frozen_chem_cache(cfg) -> bool:
    return bool(getattr(cfg, "FREEZE_CHEMBERTA_OUTCOME", False)) or _branch_phase2_chemberta_frozen_all(cfg)


def _branch_phase2_head_param(name: str, joint_ac50: bool) -> bool:
    return ("mechanism_head" in name) or ("nonmech_head" in name) or (joint_ac50 and "head_ac50" in name)


def apply_branch_phase2_trainability(
    model_module: nn.Module,
    *,
    freeze_student_trunk: bool,
    joint_ac50: bool,
) -> None:
    """Set Phase 2 trainability for non-ChemBERTa params; ChemBERTa is controlled separately."""
    for name, p in model_module.named_parameters():
        if "chemberta" in name:
            continue
        if _branch_phase2_head_param(name, joint_ac50):
            p.requires_grad = True
        elif "head_ac50" in name:
            p.requires_grad = False
        else:
            p.requires_grad = not freeze_student_trunk


def _infer_num_dr_tokens(dr_value, dr_dim: Optional[int]) -> int:
    arr = np.asarray(dr_value)
    if arr.ndim == 2:
        n = int(arr.shape[0])
        if n > 0:
            return n
    elif arr.ndim == 1 and dr_dim is not None and int(dr_dim) > 0:
        flat = int(arr.shape[0])
        if flat % int(dr_dim) == 0:
            n = flat // int(dr_dim)
            if n > 0:
                return n
    logging.warning("Could not infer num_dr_tokens from dr_tokens shape %s; using 15.", tuple(arr.shape))
    return 15


def train_protocol_conditioned_phase2(
    train_ds,
    val_loader,
    model,
    cfg,
    mechanism_w,
    nonmech_w,
    mc_iteration,
    h_chem_cache=None,
):
    """Returns (best_val_loss, eval_can_use_precomputed_cache). Restores best val weights.

    Phase 2 freeze controls: ``BRANCH_PHASE2_FREEZE_CHEMBERTA`` controls ChemBERTa, while
    ``BRANCH_PHASE2_FREEZE_SHARED_TRUNK=True`` freezes ChemBERTa plus the non-ChemBERTa shared trunk and trains
    only branch heads (+ ``head_ac50`` when joint).

    Early stopping: ``BRANCH_PHASE2_EARLY_STOP_METRIC`` if set, else ``OUTCOME_EARLY_STOP_METRIC``.
    Supported: ``loss``, ``auto``, ``macro_f1``, ``mech_ag_ant_f1``, ``nonmech2_f1``.
    ``auto`` / pool mismatch resolution picks ``nonmech2_f1`` for non-mechanism Mode pools and
    ``mech_ag_ant_f1`` for mechanism Mode (mean F1 over agonist and/or antagonist present in labels;
    inactive is supervised in CE but not part of that score). Absent active classes get CE weight 0.

    **Phase 2 loss only:** branch mechanism CE + branch non-mechanism CE + optional joint AC50 MSE.
    No teacher logit KL and no curve distillation here (those belong in Phase 1).

    AC50 in this phase only if ``BRANCH_AC50`` is ``"joint"`` (``AC50_LOSS_WEIGHT``). Otherwise ``head_ac50`` is
    frozen here; Phase 2b may train it, or stay off if ``BRANCH_AC50=="none"``.
    """
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_initialized() else 0
    device = cfg.DEVICE
    model_module = model.module if hasattr(model, "module") else model
    joint_ac50, run_phase2b = _branch_ac50_flags(cfg)
    legacy_freeze_all_but_heads = bool(getattr(cfg, "BRANCH_PHASE2_FREEZE_SHARED_TRUNK", False))
    phase2_freeze_student_trunk = legacy_freeze_all_but_heads
    phase2_chemberta_mode = _branch_phase2_chemberta_mode(cfg)
    if legacy_freeze_all_but_heads:
        phase2_chemberta_mode = "always"
    initial_freeze_chemberta = True if legacy_freeze_all_but_heads else _branch_phase2_freeze_chemberta_for_epoch(cfg, 0)
    model_module.set_chemberta_freeze(initial_freeze_chemberta)
    apply_branch_phase2_trainability(
        model_module,
        freeze_student_trunk=phase2_freeze_student_trunk,
        joint_ac50=joint_ac50,
    )
    if rank == 0:
        logging.info("    [branch Phase2] mc_iteration=%s", mc_iteration)
        if joint_ac50:
            _ac50_phase2_msg = "joint AC50 in Phase 2"
        elif run_phase2b:
            _ac50_phase2_msg = "frozen until Phase 2b"
        else:
            _ac50_phase2_msg = "frozen — no AC50 training (BRANCH_AC50=none)"
        logging.info(
            "    [branch Phase2] head_ac50 requires_grad=%s (%s)",
            joint_ac50,
            _ac50_phase2_msg,
        )
        logging.info(
            "    [branch Phase2] freeze knobs: ChemBERTa=%s%s, shared_trunk=%s",
            phase2_chemberta_mode,
            " (forced by BRANCH_PHASE2_FREEZE_SHARED_TRUNK)" if legacy_freeze_all_but_heads else "",
            phase2_freeze_student_trunk,
        )
    bs = int(getattr(cfg, "BATCH_SIZE_OUTCOME", cfg.BATCH_SIZE))
    n_train = len(train_ds)
    if n_train > 0 and bs >= n_train:
        # Only intervene when batch ≥ dataset (exactly 1 update/epoch). Modest sizes like
        # 512 on ~900 rows (~2 steps/epoch) are fine.
        bs_new = max(16, min(512, max(1, n_train // 2)))
        if bs_new != bs and rank == 0:
            logging.warning(
                "    [branch Phase2] BATCH_SIZE_OUTCOME=%s >= n_train=%s (1 update/epoch). "
                "Using batch_size=%s.",
                bs,
                n_train,
                bs_new,
            )
        bs = bs_new
    nw_tr = _branch_num_train_workers(cfg)
    dl_seed = int(getattr(cfg, "SEED", 42)) + int(mc_iteration)
    train_loader = DataLoader(
        train_ds,
        batch_size=bs,
        shuffle=True,
        collate_fn=collate_branch,
        **_branch_dl_kwargs(cfg, train=True),
        **make_train_dataloader_repro_kwargs(dl_seed, nw_tr),
    )
    chemberta_params = [
        p
        for n, p in model.named_parameters()
        if "chemberta" in n and not legacy_freeze_all_but_heads and phase2_chemberta_mode != "always"
    ]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and "chemberta" not in n]
    opt_groups = [{"params": other_params, "lr": cfg.LEARNING_RATE, "weight_decay": cfg.WEIGHT_DECAY}]
    if chemberta_params:
        opt_groups.append({"params": chemberta_params, "lr": cfg.CHEMBERTA_LR, "weight_decay": 0.0})
    if not other_params and not chemberta_params:
        raise RuntimeError(
            "branch Phase 2: no trainable parameters (check BRANCH_PHASE2_FREEZE_* knobs and branch heads)."
        )
    optimizer = torch.optim.AdamW(opt_groups)
    if rank == 0:
        trainable_names = [n for n, p in model.named_parameters() if p.requires_grad]
        logging.info(
            "    [branch Phase2] trainable parameters (showing first 20, total=%s): %s%s",
            len(trainable_names),
            trainable_names[:20],
            " …" if len(trainable_names) > 20 else "",
        )
    lambda_mech = float(getattr(cfg, "BRANCH_MECH_LOSS_WEIGHT", 1.0))
    lambda_nonmech = float(getattr(cfg, "BRANCH_NONMECH_LOSS_WEIGHT", 1.0))
    loss_scope = str(getattr(cfg, "BRANCH_TRAIN_LOSS_BRANCHES", "both") or "both").strip().lower()
    if loss_scope not in ("both", "mech", "nonmech"):
        logging.warning("Unknown BRANCH_TRAIN_LOSS_BRANCHES=%r; using both.", loss_scope)
        loss_scope = "both"
    if loss_scope == "mech":
        lambda_nonmech = 0.0
    elif loss_scope == "nonmech":
        lambda_mech = 0.0
    lambda_ac50 = float(getattr(cfg, "AC50_LOSS_WEIGHT", 1.0)) if joint_ac50 else 0.0
    L_mech_fn = nn.CrossEntropyLoss(weight=mechanism_w.to(device), ignore_index=-1, reduction="mean")
    L_nonmech_fn = nn.CrossEntropyLoss(weight=nonmech_w.to(device), ignore_index=-1, reduction="mean")
    if rank == 0:
        logging.info(
            "    [branch Phase2] mech (3-class) + nonmech (2-class) CE | joint AC50 in Phase 2: %s (lambda_ac50=%s) | loss_scope=%s",
            joint_ac50,
            lambda_ac50,
            loss_scope,
        )
        logging.info(
            "    [branch Phase2] loss coefficients: lambda_mech=%.4f lambda_nonmech=%.4f (BRANCH_*_LOSS_WEIGHT; scope=%s)",
            lambda_mech,
            lambda_nonmech,
            loss_scope,
        )
    mse_loss = nn.MSELoss(reduction="mean")
    scaler = get_scaler() if cfg.USE_AMP else None
    _label_df = getattr(train_ds, "df", None)
    if isinstance(_label_df, pd.DataFrame) and len(_label_df) > 0:
        early_stop_metric = resolve_phase2_early_stop_metric_for_pool(cfg, _label_df)
    else:
        early_stop_metric = _parse_branch_phase2_early_stop_metric(cfg)
        if early_stop_metric == "auto":
            early_stop_metric = "loss"
    _branch_es = getattr(cfg, "BRANCH_PHASE2_EARLY_STOP_METRIC", None)
    if rank == 0:
        logging.info(
            "    [branch Phase2] early stopping: val metric=%s (from %s; resolved for this train pool)",
            early_stop_metric,
            "BRANCH_PHASE2_EARLY_STOP_METRIC" if _branch_es is not None else "OUTCOME_EARLY_STOP_METRIC",
        )
    best_val = float("inf")
    best_val_metric_score = float("-inf")
    best_loss_only = float("inf")
    patience_counter = 0
    best_state = None
    best_state_by_loss = None
    phase2_used_live_chemberta_forward = False

    for epoch in range(cfg.MAX_EPOCHS_OUTCOME):
        freeze = True if legacy_freeze_all_but_heads else _branch_phase2_freeze_chemberta_for_epoch(cfg, epoch)
        model_module.set_chemberta_freeze(freeze)
        use_cache_epoch = freeze and h_chem_cache is not None
        if h_chem_cache is not None and not use_cache_epoch:
            phase2_used_live_chemberta_forward = True
        model.train()
        train_losses = []
        n_skip_no_sup = 0
        for batch in train_loader:
            smiles = batch["smiles"]
            protocol_idx = batch["protocol_indices"].to(device, non_blocking=True)
            mech3_label = batch["mech3_label"].to(device)
            nonmech2_label = batch["nonmech2_label"].to(device)
            branch_is_mech = batch["branch_is_mech"].to(device)
            ac50_log = batch["ac50_log"].to(device)
            assay_meta = _batch_assay_meta_to_device(batch, device, non_blocking=True)
            fk = _branch_student_forward_kwargs(batch, device, non_blocking=True)
            cache_this = h_chem_cache if use_cache_epoch else None
            optimizer.zero_grad(set_to_none=True)
            autocast_ctx = get_autocast() if cfg.USE_AMP else get_autocast_disabled()
            with autocast_ctx:
                mech_logits, nonmech_logits, ac50_pred, _, _, _ = branch_forward(
                    model, smiles, protocol_idx, batch, device, h_chem_cache=cache_this
                )
                mask_mech = (branch_is_mech == 1) & (mech3_label >= 0)
                mask_nonmech = (branch_is_mech == 0) & (nonmech2_label >= 0)
                if loss_scope == "mech":
                    mask_nonmech = mask_nonmech & False
                elif loss_scope == "nonmech":
                    mask_mech = mask_mech & False
                # Branch-conditioned AC50: mech assays with true active only; non-mech with CC2-active.
                if loss_scope == "mech":
                    ac50_sup = (branch_is_mech == 1) & (mech3_label >= 0) & (mech3_label <= 1)
                elif loss_scope == "nonmech":
                    ac50_sup = (branch_is_mech == 0) & (nonmech2_label == NONMECH_CLASS_ACTIVE)
                else:
                    ac50_sup = (
                        ((branch_is_mech == 1) & (mech3_label >= 0) & (mech3_label <= 1))
                        | ((branch_is_mech == 0) & (nonmech2_label == NONMECH_CLASS_ACTIVE))
                    )
                valid_ac50 = ~torch.isnan(ac50_log) & ac50_sup
                # Pan pool + BRANCH_TRAIN_LOSS_BRANCHES=mech|nonmech: a batch can be entirely the
                # other Mode (often a short DataLoader remainder) → constant 0 loss, no grad_fn.
                if not (mask_mech.any() or mask_nonmech.any() or (float(lambda_ac50) != 0.0 and valid_ac50.any())):
                    n_skip_no_sup += 1
                    continue
                L_mech = (
                    L_mech_fn(mech_logits[mask_mech], mech3_label[mask_mech])
                    if mask_mech.any()
                    else mech_logits.sum() * 0.0
                )
                L_nonmech = (
                    L_nonmech_fn(nonmech_logits[mask_nonmech], nonmech2_label[mask_nonmech])
                    if mask_nonmech.any()
                    else nonmech_logits.sum() * 0.0
                )
                L_ac50 = (
                    mse_loss(ac50_pred[valid_ac50], ac50_log[valid_ac50])
                    if valid_ac50.any()
                    else ac50_pred.sum() * 0.0
                )
                loss = (
                    lambda_mech * L_mech
                    + lambda_nonmech * L_nonmech
                    + float(lambda_ac50) * L_ac50
                )
            if not loss.requires_grad:
                n_skip_no_sup += 1
                continue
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

        if n_skip_no_sup and rank == 0:
            logging.warning(
                "    [branch Phase2] epoch=%s skipped %s batch(es) with no loss_scope=%s supervision "
                "(pan pool remainder / other-Mode-only batch; seed=SEED+mc_iter).",
                epoch,
                n_skip_no_sup,
                loss_scope,
            )

        if val_loader is None:
            best_val = float(np.mean(train_losses)) if train_losses else float("inf")
            continue

        model.eval()
        val_mech_sum = 0.0
        val_mech_n = 0
        val_nonmech_sum = 0.0
        val_nonmech_n = 0
        val_ac50_sum = 0.0
        val_ac50_n = 0
        val_mech_yt = []
        val_mech_yp = []
        val_nonmech_yt = []
        val_nonmech_yp = []
        with torch.no_grad():
            for batch in val_loader:
                protocol_idx = batch["protocol_indices"].to(device)
                mech3_label = batch["mech3_label"].to(device)
                nonmech2_label = batch["nonmech2_label"].to(device)
                branch_is_mech = batch["branch_is_mech"].to(device)
                ac50_log = batch["ac50_log"].to(device)
                assay_meta = _batch_assay_meta_to_device(batch, device)
                fk = _branch_student_forward_kwargs(batch, device)
                cache_this = h_chem_cache if use_cache_epoch else None
                autocast_ctx = get_autocast() if cfg.USE_AMP else get_autocast_disabled()
                with autocast_ctx:
                    mech_logits, nonmech_logits, ac50_pred, _, _, _ = branch_forward(
                        model, batch["smiles"], protocol_idx, batch, device, h_chem_cache=cache_this
                    )
                    mask_mech = (branch_is_mech == 1) & (mech3_label >= 0)
                    mask_nonmech = (branch_is_mech == 0) & (nonmech2_label >= 0)
                    if loss_scope == "mech":
                        mask_nonmech = mask_nonmech & False
                    elif loss_scope == "nonmech":
                        mask_mech = mask_mech & False
                    # Same weighted mean CE as training (L_mech_fn / L_nonmech_fn). Aggregate as
                    # sum_b (mean_b * n_b) / sum_b n_b — not mean of batch means (wrong if batch sizes differ).
                    if mask_mech.any():
                        nb_m = int(mask_mech.sum().item())
                        val_mech_sum += float(L_mech_fn(mech_logits[mask_mech], mech3_label[mask_mech]).item()) * nb_m
                        val_mech_n += nb_m
                    if mask_nonmech.any():
                        nb_nm = int(mask_nonmech.sum().item())
                        val_nonmech_sum += float(
                            L_nonmech_fn(nonmech_logits[mask_nonmech], nonmech2_label[mask_nonmech]).item()
                        ) * nb_nm
                        val_nonmech_n += nb_nm
                    if loss_scope == "mech":
                        ac50_sup = (branch_is_mech == 1) & (mech3_label >= 0) & (mech3_label <= 1)
                    elif loss_scope == "nonmech":
                        ac50_sup = (branch_is_mech == 0) & (nonmech2_label == NONMECH_CLASS_ACTIVE)
                    else:
                        ac50_sup = (
                            ((branch_is_mech == 1) & (mech3_label >= 0) & (mech3_label <= 1))
                            | ((branch_is_mech == 0) & (nonmech2_label == NONMECH_CLASS_ACTIVE))
                        )
                    valid_ac50 = ~torch.isnan(ac50_log) & ac50_sup
                    if valid_ac50.any():
                        se = F.mse_loss(ac50_pred[valid_ac50], ac50_log[valid_ac50], reduction="sum")
                        val_ac50_sum += float(se.item())
                        val_ac50_n += int(valid_ac50.sum().item())
                if early_stop_metric in ("macro_f1", "mech_ag_ant_f1") and mask_mech.any():
                    yt = mech3_label[mask_mech].detach().cpu().numpy()
                    yp = mech_logits.argmax(dim=1)[mask_mech].detach().cpu().numpy()
                    val_mech_yt.append(yt)
                    val_mech_yp.append(yp)
                if early_stop_metric == "nonmech2_f1" and mask_nonmech.any():
                    yt_nm = nonmech2_label[mask_nonmech].detach().cpu().numpy()
                    yp_nm = nonmech_logits.argmax(dim=1)[mask_nonmech].detach().cpu().numpy()
                    val_nonmech_yt.append(yt_nm)
                    val_nonmech_yp.append(yp_nm)
        val_mech = val_mech_sum / val_mech_n if val_mech_n > 0 else 0.0
        val_nonmech = val_nonmech_sum / val_nonmech_n if val_nonmech_n > 0 else 0.0
        val_ac50 = val_ac50_sum / val_ac50_n if val_ac50_n > 0 else 0.0

        avg_val = (
            lambda_mech * val_mech
            + lambda_nonmech * val_nonmech
            + float(lambda_ac50) * val_ac50
        )
        if val_mech_n == 0 and val_nonmech_n == 0 and val_ac50_n == 0:
            avg_val = float("inf")
        val_metric_score = np.nan
        if early_stop_metric in ("macro_f1", "mech_ag_ant_f1") and val_mech_yt:
            yt = np.concatenate(val_mech_yt)
            yp = np.concatenate(val_mech_yp)
            if early_stop_metric == "macro_f1":
                val_metric_score = mech_macro_f1_from_label_arrays(yt, yp)
            else:
                val_metric_score = mech_ag_ant_f1_from_label_arrays(yt, yp)
        elif early_stop_metric == "nonmech2_f1" and val_nonmech_yt:
            val_metric_score = nonmech2_f1_from_label_arrays(
                np.concatenate(val_nonmech_yt), np.concatenate(val_nonmech_yp)
            )
        if (epoch + 1) % 2 == 0 and rank == 0:
            extra = ""
            if early_stop_metric in _F1_EARLY_STOP_METRICS and np.isfinite(val_metric_score):
                extra = f" val_{early_stop_metric}={val_metric_score:.4f}"
            logging.info(
                f"    [branch Phase2] epoch {epoch+1}/{cfg.MAX_EPOCHS_OUTCOME}: "
                f"train_loss={np.mean(train_losses):.4f} val_loss={avg_val:.4f}{extra}"
            )
        if avg_val < best_loss_only and np.isfinite(avg_val):
            best_loss_only = float(avg_val)
            best_state_by_loss = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if early_stop_metric in _F1_EARLY_STOP_METRICS:
            improved = np.isfinite(val_metric_score) and val_metric_score > best_val_metric_score
        else:
            improved = avg_val < best_val
        if improved:
            best_val = avg_val
            if early_stop_metric in _F1_EARLY_STOP_METRICS:
                best_val_metric_score = float(val_metric_score)
            patience_counter = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
        if patience_counter >= cfg.PATIENCE:
            if rank == 0:
                logging.info(f"    Early stopping branch Phase2 at epoch {epoch+1} (metric={early_stop_metric})")
            break

    # If F1-based early-stop never left 0 (majority-class collapse / too few steps), fall back to
    # best val CE — otherwise we restore near-init heads from the first epoch's 0.0 F1.
    if (
        early_stop_metric in _F1_EARLY_STOP_METRICS
        and best_state_by_loss is not None
        and (not np.isfinite(best_val_metric_score) or best_val_metric_score <= 0.0)
    ):
        best_state = best_state_by_loss
        best_val = best_loss_only
        if rank == 0:
            logging.warning(
                "    [branch Phase2] best val_%s=%.4f (stuck at ≤0) — restoring best val_loss=%.4f instead.",
                early_stop_metric,
                float(best_val_metric_score) if np.isfinite(best_val_metric_score) else float("nan"),
                best_loss_only,
            )

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if rank == 0:
            msg = f"    Restored Phase2 weights from best val checkpoint (early_stop={early_stop_metric}, best_val_loss={best_val:.4f}"
            if early_stop_metric in _F1_EARLY_STOP_METRICS and np.isfinite(best_val_metric_score):
                msg += f", best_val_{early_stop_metric}={best_val_metric_score:.4f}"
            logging.info(msg + ").")
    if phase2_freeze_student_trunk:
        _restore_student_trainability_after_ac50_phase(model_module, cfg)
        if rank == 0:
            logging.info(
                "    [branch Phase2] Restored non-ChemBERTa parameter requires_grad after heads-only Phase 2."
            )
    else:
        model_module.set_chemberta_freeze(
            True if legacy_freeze_all_but_heads else _branch_phase2_chemberta_frozen_all(cfg)
        )
    if not joint_ac50:
        _set_head_ac50_requires_grad(model_module, run_phase2b)
    eval_can_use_precomputed_cache = h_chem_cache is not None and not phase2_used_live_chemberta_forward
    _shutdown_dataloader_workers(train_loader)
    gc.collect()
    return best_val, eval_can_use_precomputed_cache


def _true_active_finite_ac50_indices(train_df_curve: pd.DataFrame) -> list:
    """Row indices for Phase 2b AC50 training: **branch-conditioned** true actives with finite ``ac50_log``.

    Matches the ``ac50_sup`` mask in Phase 2 joint AC50 and Phase 2b:
    * mechanism Mode: ``mech3_label`` in 0–1 (agonist / antagonist);
    * non-mechanism Mode: ``nonmech2_label == NONMECH_CLASS_ACTIVE`` (CC2-based active).

    (Legacy ``outcome_label`` 1–3 alone can miss non-mech actives with unknown flat outcome.)
    """
    df = add_branch_labels(train_df_curve.copy())
    if "ac50_log" not in df.columns:
        return []
    br = df["branch_is_mech"].astype(int).values
    m3 = df["mech3_label"].astype(int).values
    n2 = df["nonmech2_label"].astype(int).values
    alog = pd.to_numeric(df["ac50_log"], errors="coerce").values
    out = []
    for i in range(len(df)):
        if not np.isfinite(alog[i]):
            continue
        if br[i] == 1 and (m3[i] >= 0) and (m3[i] <= 1):
            out.append(i)
        elif br[i] == 0 and (n2[i] == NONMECH_CLASS_ACTIVE):
            out.append(i)
    return out


def _reset_head_ac50_linear(head: nn.Linear) -> None:
    nn.init.xavier_uniform_(head.weight)
    if head.bias is not None:
        nn.init.zeros_(head.bias)


def _apply_phase2b_ac50_training_mode(model_module: nn.Module, cfg) -> None:
    """Phase 2b: MSE on AC50 — activity/mechanism/non-mechanism branch heads always frozen.

    Default (``BRANCH_AC50_PHASE2B_FREEZE_SHARED_TRUNK=True``): train **only** ``head_ac50`` so Phase-2 ``z`` is unchanged.
    If False: also train ``protocol_emb`` + ``cls_projector`` (legacy; can shift ``p(active)`` without updating activity weights).
    """
    freeze_shared = bool(getattr(cfg, "BRANCH_AC50_PHASE2B_FREEZE_SHARED_TRUNK", True))
    freeze_chem = _branch_can_reuse_frozen_chem_cache(cfg)
    model_module.set_chemberta_freeze(freeze_chem)
    for name, p in model_module.named_parameters():
        if "chemberta" in name:
            p.requires_grad = False
        elif "activity_head" in name or "mechanism_head" in name or "nonmech_head" in name or "mech_projector" in name:
            p.requires_grad = False
        elif freeze_shared:
            p.requires_grad = ("head_ac50" in name)
        else:
            p.requires_grad = True


def _restore_student_trainability_after_ac50_phase(model_module: nn.Module, cfg) -> None:
    """Restore non-ChemBERTa modules after a heads-only phase; keep ChemBERTa per Phase 2 policy."""
    model_module.set_chemberta_freeze(_branch_phase2_chemberta_frozen_all(cfg))
    for name, p in model_module.named_parameters():
        if "chemberta" in name:
            continue
        p.requires_grad = True


def train_branch_ac50_phase(
    train_ds_full,
    val_loader,
    model,
    cfg,
    train_df_curve: pd.DataFrame,
    mc_iteration: int,
    h_chem_cache=None,
    eval_can_use_precomputed_cache: bool = False,
):
    """MSE train ``head_ac50`` on true actives with finite AC50; val MSE on same mask. Returns best val MSE or inf."""
    import torch.distributed as dist

    rank = dist.get_rank() if dist.is_initialized() else 0
    device = cfg.DEVICE
    model_module = model.module if hasattr(model, "module") else model

    idx = _true_active_finite_ac50_indices(train_df_curve)
    if not idx:
        if rank == 0:
            logging.warning(
                "    [branch Phase2b AC50] No train rows with true active outcome (1–3) and finite ac50_log; skip AC50 head training."
            )
        return float("inf")

    if rank == 0:
        logging.info(
            "    [branch Phase2b AC50] Training head on %s / %s train curves (true actives, finite AC50)",
            f"{len(idx):,}",
            f"{len(train_df_curve):,}",
        )

    # Phase 2b starts from a fresh AC50 head, then immediately freezes/unfreezes modules for the
    # AC50-only optimization regime. Keep these two calls adjacent so trainability setup does not
    # accidentally overwrite or partially mutate the just-reset head parameters.
    _reset_head_ac50_linear(model_module.head_ac50)
    _apply_phase2b_ac50_training_mode(model_module, cfg)
    if rank == 0:
        fz = bool(getattr(cfg, "BRANCH_AC50_PHASE2B_FREEZE_SHARED_TRUNK", True))
        logging.info(
            "    [branch Phase2b AC50] trainable: %s (activity/mechanism frozen; ChemBERTa frozen=%s)",
            "head_ac50 only — shared trunk frozen" if fz else "protocol_emb + assay metadata embs + cls_projector + head_ac50",
            _branch_can_reuse_frozen_chem_cache(cfg),
        )

    bs = getattr(cfg, "BATCH_SIZE_OUTCOME", cfg.BATCH_SIZE)
    nw_2b = _branch_num_train_workers(cfg)
    dl_seed_2b = int(getattr(cfg, "SEED", 42)) + int(mc_iteration)
    train_loader = DataLoader(
        Subset(train_ds_full, idx),
        batch_size=bs,
        shuffle=True,
        collate_fn=collate_branch,
        **_branch_dl_kwargs(cfg, train=True),
        **make_train_dataloader_repro_kwargs(dl_seed_2b, nw_2b),
    )

    params = [p for p in model.parameters() if p.requires_grad]
    lr = float(cfg.LEARNING_RATE)
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=cfg.WEIGHT_DECAY)
    mse_loss = nn.MSELoss(reduction="mean")
    scaler = get_scaler() if cfg.USE_AMP else None

    max_epochs = int(cfg.MAX_EPOCHS_OUTCOME)
    patience = int(cfg.PATIENCE)

    use_cache_epoch = h_chem_cache is not None and eval_can_use_precomputed_cache and _branch_can_reuse_frozen_chem_cache(cfg)

    best_val_mse = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(max_epochs):
        model.train()
        train_losses = []
        for batch in train_loader:
            smiles = batch["smiles"]
            protocol_idx = batch["protocol_indices"].to(device, non_blocking=True)
            ac50_log = batch["ac50_log"].to(device)
            assay_meta = _batch_assay_meta_to_device(batch, device, non_blocking=True)
            fk = _branch_student_forward_kwargs(batch, device, non_blocking=True)
            cache_this = h_chem_cache if use_cache_epoch else None
            optimizer.zero_grad(set_to_none=True)
            autocast_ctx = get_autocast() if cfg.USE_AMP else get_autocast_disabled()
            with autocast_ctx:
                _, _, ac50_pred, _, _, _ = branch_forward(
                    model, smiles, protocol_idx, batch, device, h_chem_cache=cache_this
                )
                mech3_label = batch["mech3_label"].to(device)
                nonmech2_label = batch["nonmech2_label"].to(device)
                branch_is_mech = batch["branch_is_mech"].to(device)
                ac50_sup = (
                    ((branch_is_mech == 1) & (mech3_label >= 0) & (mech3_label <= 1))
                    | ((branch_is_mech == 0) & (nonmech2_label == NONMECH_CLASS_ACTIVE))
                )
                valid = ~torch.isnan(ac50_log) & ac50_sup
                if not valid.any():
                    continue
                loss = mse_loss(ac50_pred[valid], ac50_log[valid])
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

        if val_loader is None:
            best_val_mse = float(np.mean(train_losses)) if train_losses else float("inf")
            continue

        model.eval()
        val_se = 0.0
        val_n = 0
        with torch.no_grad():
            for batch in val_loader:
                b = len(batch["smiles"])
                protocol_idx = batch["protocol_indices"].to(device)
                ac50_log = batch["ac50_log"].to(device)
                assay_meta = _batch_assay_meta_to_device(batch, device)
                fk = _branch_student_forward_kwargs(batch, device)
                cache_this = h_chem_cache if use_cache_epoch else None
                autocast_ctx = get_autocast() if cfg.USE_AMP else get_autocast_disabled()
                with autocast_ctx:
                    _, _, ac50_pred, _, _, _ = branch_forward(
                        model, batch["smiles"], protocol_idx, batch, device, h_chem_cache=cache_this
                    )
                mech3_label = batch["mech3_label"].to(device)
                nonmech2_label = batch["nonmech2_label"].to(device)
                branch_is_mech = batch["branch_is_mech"].to(device)
                ac50_sup = (
                    ((branch_is_mech == 1) & (mech3_label >= 0) & (mech3_label <= 1))
                    | ((branch_is_mech == 0) & (nonmech2_label == NONMECH_CLASS_ACTIVE))
                )
                valid = ~torch.isnan(ac50_log) & ac50_sup
                if valid.any():
                    err = (ac50_pred[valid].float() - ac50_log[valid].float()) ** 2
                    val_se += float(err.sum().item())
                    val_n += int(valid.sum().item())

        avg_train = float(np.mean(train_losses)) if train_losses else float("inf")
        if val_n > 0:
            val_mse = val_se / val_n
        else:
            val_mse = avg_train
            if rank == 0 and epoch == 0:
                logging.warning(
                    "    [branch Phase2b AC50] Val has no true-active finite-AC50 rows; using train MSE for early stopping."
                )

        if (epoch + 1) % 2 == 0 and rank == 0:
            logging.info(
                f"    [branch Phase2b AC50] epoch {epoch+1}/{max_epochs}: train_mse={avg_train:.6f} val_mse={val_mse:.6f}"
            )

        improved = val_mse < best_val_mse
        if improved:
            best_val_mse = val_mse
            patience_counter = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
        if patience_counter >= patience:
            if rank == 0:
                logging.info(f"    Early stopping branch Phase2b AC50 at epoch {epoch+1}")
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        if rank == 0:
            logging.info(f"    Restored Phase2b AC50 weights (best val_mse={best_val_mse:.6f}).")

    _restore_student_trainability_after_ac50_phase(model_module, cfg)
    _shutdown_dataloader_workers(train_loader)
    gc.collect()
    return best_val_mse


def _score_activity_threshold(t, p_active, activity_true, metric: str, cfg=None) -> float:
    metric = str(metric).strip().lower()
    pred_bin = (p_active >= t).astype(np.int64)
    m_bin = (activity_true >= 0) & (activity_true <= 1)
    if metric == "binary_f1":
        if m_bin.sum() == 0:
            return 0.0
        return float(f1_score(activity_true[m_bin], pred_bin[m_bin], pos_label=1, average="binary", zero_division=0))
    # Precision on predicting active (class 1): TP / (TP+FP). Higher threshold -> usually higher precision, lower recall.
    if metric == "binary_precision_active":
        if m_bin.sum() == 0:
            return 0.0
        return float(
            precision_score(activity_true[m_bin], pred_bin[m_bin], pos_label=1, average="binary", zero_division=0)
        )
    if metric == "binary_recall_active":
        if m_bin.sum() == 0:
            return 0.0
        return float(
            recall_score(activity_true[m_bin], pred_bin[m_bin], pos_label=1, average="binary", zero_division=0)
        )
    if metric == "binary_fbeta_active":
        cfg = cfg if cfg is not None else ProtocolConfig
        beta = float(getattr(cfg, "BRANCH_ACTIVITY_THRESHOLD_FBETA", 0.5))
        if m_bin.sum() == 0:
            return 0.0
        return float(
            fbeta_score(
                activity_true[m_bin],
                pred_bin[m_bin],
                beta=beta,
                pos_label=1,
                average="binary",
                zero_division=0,
            )
        )
    raise ValueError(
        f"Unknown BRANCH_ACTIVITY_THRESHOLD_METRIC: {metric!r}. "
        "Use binary_f1, binary_precision_active, binary_recall_active, binary_fbeta_active."
    )


def tune_activity_threshold_on_val(
    p_active,
    activity_true,
    metric: str,
    step: float,
    fixed=None,
    cfg=None,
):
    """Grid-search threshold on p(active).

    Metrics: ``binary_f1``, ``binary_precision_active``, ``binary_recall_active``, ``binary_fbeta_active`` —
    all are **binary activity** (``assay_positive_label`` / ``activity_label``), pooled over valid rows.

    For ``binary_precision_active``, pure max precision is degenerate (very high t → almost no predicted
    actives, high precision, zero recall). When ``BRANCH_ACTIVITY_THRESHOLD_MIN_RECALL`` > 0, only
    thresholds with at least that recall on val are considered; if none qualify, fall back to ``binary_f1`` tuning.
    """
    p_active = np.asarray(p_active, dtype=np.float64).ravel()
    activity_true = np.asarray(activity_true).ravel()
    cfg = cfg if cfg is not None else ProtocolConfig
    if fixed is not None:
        t = float(fixed)
        return t, _score_activity_threshold(t, p_active, activity_true, metric, cfg=cfg)
    grid = np.arange(float(step), 1.0, float(step), dtype=np.float64)
    if grid.size == 0:
        grid = np.array([0.5], dtype=np.float64)

    def _scan(metric_name: str):
        best_t, best_s = 0.5, -1.0
        for t in grid:
            s = _score_activity_threshold(float(t), p_active, activity_true, metric_name, cfg=cfg)
            if s > best_s:
                best_s, best_t = s, float(t)
        return best_t, best_s

    metric = str(metric).strip().lower()
    min_rec = float(getattr(cfg, "BRANCH_ACTIVITY_THRESHOLD_MIN_RECALL", 0.25))

    if metric == "binary_precision_active" and min_rec > 0.0:
        candidates = []
        for t in grid:
            r = _score_activity_threshold(float(t), p_active, activity_true, "binary_recall_active", cfg=cfg)
            if r < min_rec:
                continue
            p = _score_activity_threshold(float(t), p_active, activity_true, "binary_precision_active", cfg=cfg)
            candidates.append((float(t), p, r))
        if candidates:
            candidates.sort(key=lambda x: (-x[1], -x[2]))
            best_t, best_p, best_r = candidates[0]
            logging.info(
                "  Activity threshold: precision tuning with min val recall=%.3f → t=%.4f precision=%.4f recall=%.4f",
                min_rec,
                best_t,
                best_p,
                best_r,
            )
            return best_t, best_p
        logging.warning(
            "  No threshold on val grid achieved recall >= %.3f for binary_precision_active; "
            "falling back to binary_f1 threshold search.",
            min_rec,
        )
        return _scan("binary_f1")

    best_t, best_s = _scan(metric)
    return best_t, best_s


@dataclass
class BranchEvalResult:
    """Outputs from ``evaluate_protocol_conditioned_outcome_model`` (mech + non-mech branch heads).

    ``outcome_label`` is the flat dataset reference label (0–3) kept for reporting/auditing. Primary branch metrics use
    ``mech_pred`` on ``branch_is_mech==1`` rows and ``nonmech_pred`` on ``branch_is_mech==0`` rows.
    ``ac50_pred`` is the raw head output; operational AC50 exports gate on branch-consistent predicted active
    (see :func:`accumulate_test_ac50_mc_rows`).
    """

    split_name: str
    smiles: List[str]
    protocol_names: List[str]
    outcome_label: np.ndarray
    activity_true: np.ndarray
    activity_pred: np.ndarray
    p_active: np.ndarray
    branch_is_mech: np.ndarray
    mech_true: np.ndarray
    mech_pred: np.ndarray
    nonmech_true: np.ndarray
    nonmech_pred: np.ndarray
    ac50_pred: np.ndarray
    ac50_obs: np.ndarray
    branch_softmax: Optional[List[Optional[np.ndarray]]] = None
    cas: Optional[List[str]] = None
    sample_name: Optional[List[str]] = None


def _empty_branch_eval_result(split_name: str) -> BranchEvalResult:
    z = np.array([], dtype=np.int64)
    zf = np.array([], dtype=np.float64)
    return BranchEvalResult(
        split_name=split_name,
        smiles=[],
        protocol_names=[],
        outcome_label=z,
        activity_true=z,
        activity_pred=z,
        p_active=zf,
        branch_is_mech=z,
        mech_true=z,
        mech_pred=z,
        nonmech_true=z,
        nonmech_pred=z,
        ac50_pred=zf,
        ac50_obs=zf,
        branch_softmax=None,
        cas=None,
        sample_name=None,
    )


def branch_flat_outcome_and_activity_for_report(
    ev: BranchEvalResult,
    activity_threshold: Optional[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Branch-conditioned inputs to ``generate_outcome_classification_report`` / diagnostics.

    **Mechanism branch:** flat outcome reference from ``outcome_pred_mech_flat_only`` (3-class head → flat 0–3; non-mech ``-1``).
    When ``activity_threshold`` is set, rows below threshold are forced to flat inactive ``0`` so flat-outcome metrics match
    probability-gated evaluation; ``activity_pred`` is ``p_active >= t``. When threshold is off, uses the eval run's
    ``activity_pred`` (argmax path from :func:`evaluate_protocol_conditioned_outcome_model`).
    """
    ref = outcome_pred_mech_flat_only(ev.branch_is_mech, ev.mech_pred)
    pa = np.asarray(ev.p_active, dtype=np.float64).ravel()
    if activity_threshold is not None:
        t = float(activity_threshold)
        flat_pred = np.where(pa >= t, ref, 0).astype(np.int64)
        act_pred = (pa >= t).astype(np.int64)
    else:
        flat_pred = ref
        act_pred = np.asarray(ev.activity_pred, dtype=np.int64).ravel()
    return flat_pred, act_pred


def filter_branch_eval_result_by_protocols(
    ev: BranchEvalResult,
    protocol_names: List[str],
    *,
    split_name: Optional[str] = None,
) -> BranchEvalResult:
    """Keep only rows whose protocol is in ``protocol_names`` (Tox21 test slice for external allowlist)."""
    wanted = {str(p).strip() for p in protocol_names if str(p).strip()}
    if not wanted:
        return _empty_branch_eval_result(split_name or f"{ev.split_name}_protocol_filtered")
    proto = [str(p).strip() for p in ev.protocol_names]
    mask = np.asarray([p in wanted for p in proto], dtype=bool)
    if mask.size == 0 or not mask.any():
        return _empty_branch_eval_result(split_name or f"{ev.split_name}_protocol_filtered")

    def _take_list(xs: Optional[List]):
        if xs is None:
            return None
        return [xs[i] for i in range(len(xs)) if mask[i]]

    def _take_arr(a: np.ndarray) -> np.ndarray:
        return np.asarray(a)[mask]

    return BranchEvalResult(
        split_name=split_name or f"{ev.split_name}_protocol_filtered",
        smiles=_take_list(ev.smiles),
        protocol_names=_take_list(ev.protocol_names),
        outcome_label=_take_arr(ev.outcome_label),
        activity_true=_take_arr(ev.activity_true),
        activity_pred=_take_arr(ev.activity_pred),
        p_active=_take_arr(ev.p_active),
        branch_is_mech=_take_arr(ev.branch_is_mech),
        mech_true=_take_arr(ev.mech_true),
        mech_pred=_take_arr(ev.mech_pred),
        nonmech_true=_take_arr(ev.nonmech_true),
        nonmech_pred=_take_arr(ev.nonmech_pred),
        ac50_pred=_take_arr(ev.ac50_pred),
        ac50_obs=_take_arr(ev.ac50_obs),
        branch_softmax=_take_list(ev.branch_softmax),
        cas=_take_list(ev.cas),
        sample_name=_take_list(ev.sample_name),
    )


def metrics_from_branch_eval_result(
    ev: BranchEvalResult,
    *,
    activity_threshold: Optional[float],
    result_dir,
    iteration: Optional[int] = None,
    write_outcome_report_txt: bool = False,
) -> dict:
    """Classification + diagnostic metrics for an already-evaluated :class:`BranchEvalResult`."""
    if not ev.smiles:
        nan = float("nan")
        return {
            "n_test_rows": 0,
            "mech3_acc": nan,
            "mech3_f1_macro": nan,
            "nonmech2_acc": nan,
            "nonmech2_f1": nan,
            "activity_acc": nan,
            "activity_auroc": nan,
            "activity_f1_binary": nan,
            "mech_branch_3class_acc": nan,
            "mech_branch_3class_f1_macro": nan,
            "nonmech_head_acc": nan,
            "nonmech_branch_2class_f1_macro": nan,
            "nonmech_head_f1_binary": nan,
            "branch_activity_threshold": float(activity_threshold)
            if activity_threshold is not None
            else nan,
        }
    tp_rep, ap_rep = branch_flat_outcome_and_activity_for_report(ev, activity_threshold)
    metrics = mc.generate_outcome_classification_report(
        ev.outcome_label,
        tp_rep,
        ev.split_name,
        result_dir,
        iteration=iteration,
        branch_activity_true=ev.activity_true,
        branch_activity_pred=ap_rep,
        branch_mech_true=ev.mech_true,
        branch_mech_pred=ev.mech_pred,
        branch_is_mech=ev.branch_is_mech,
        branch_nonmech_true=ev.nonmech_true,
        branch_nonmech_pred=ev.nonmech_pred,
        branch_mech_head_three_class=True,
        write_outcome_report_txt=write_outcome_report_txt,
    )
    diag = compute_branch_diagnostic_metrics(
        ev.activity_true,
        ap_rep,
        ev.p_active,
        ev.mech_true,
        ev.mech_pred,
        branch_is_mech=ev.branch_is_mech,
        nonmech_true=ev.nonmech_true,
        nonmech_pred=ev.nonmech_pred,
    )
    metrics.update(diag)
    metrics["n_test_rows"] = int(len(ev.smiles))
    metrics["branch_activity_threshold"] = (
        float(activity_threshold) if activity_threshold is not None else float("nan")
    )
    return metrics


def should_report_external_protocol_test(
    external_protocol_names: List[str],
    all_protocol_names: List[str],
    *,
    single_protocol: Optional[str] = None,
) -> bool:
    """True for pan-train + restricted ``--external-protocol`` (extra Tox21 test slice).

    Skipped when ``--protocol`` already makes TEST single-assay, or the allowlist equals the
    full teacher panel (would duplicate pan TEST).
    """
    if single_protocol is not None and str(single_protocol).strip():
        return False
    ext = [str(p).strip() for p in external_protocol_names if str(p).strip()]
    allp = [str(p).strip() for p in all_protocol_names if str(p).strip()]
    if not ext or not allp:
        return False
    return set(ext) != set(allp)


def evaluate_protocol_conditioned_outcome_model(
    model,
    data_loader,
    cfg,
    split_name,
    h_chem_cache=None,
    activity_threshold=None,
    omit_ac50_pred: bool = False,
    return_softmax_probs: bool = False,
) -> BranchEvalResult:
    """Run model on ``data_loader`` and return a :class:`BranchEvalResult`.

    **Branch-only heads (no top-level activity):** ``p_active`` is the branch-appropriate "active" mass — on mechanism
    assays, sum of softmax probs for agonist / antagonist (classes 0–1); on non-mechanism assays, softmax prob for class
    ``active`` (index 0). If ``activity_threshold`` is a float, binary activity is ``p_active >= threshold``; otherwise
    it follows each branch head's argmax (mech: active if class ∈ {0,1}; non-mech: active if class 0, inactive if 1).

    If ``omit_ac50_pred`` (e.g. AC50 head never trained), ``ac50_pred`` is NaN per row.

    If ``return_softmax_probs``, fills ``branch_softmax`` with the branch-relevant softmax per row
    (mechanism rows: shape ``(3,)``; non-mechanism rows: shape ``(2,)``; unknown branch: ``None``), plus
    ``cas`` and ``sample_name`` for MC test CSV exports.
    """
    model.eval()
    device = cfg.DEVICE
    outcome_label_all = []
    smiles_all, protocol_names_all = [], []
    ac50_pred_all, ac50_obs_all = [], []
    activity_true_all, activity_pred_all, p_active_all = [], [], []
    mech_true_all, mech_pred_all = [], []
    nonmech_true_all, nonmech_pred_all = [], []
    branch_all = []
    branch_softmax_rows: List[Optional[np.ndarray]] = []
    cas_all, sample_name_all = [], []
    thr = activity_threshold
    with torch.no_grad():
        for batch in data_loader:
            smiles = batch["smiles"]
            protocol_idx = batch["protocol_indices"].to(device)
            ot = batch["outcome_label"].to(device)
            ac50_log = batch["ac50_log"].to(device)
            act_lab = batch["activity_label"].to(device)
            mech_lab = batch["mech3_label"].to(device)
            nonmech2_lab = batch["nonmech2_label"].to(device)
            branch_is_mech = batch["branch_is_mech"].to(device)
            assay_meta = _batch_assay_meta_to_device(batch, device)
            fk = _branch_student_forward_kwargs(batch, device)
            cache = h_chem_cache if (_branch_can_reuse_frozen_chem_cache(cfg) and h_chem_cache is not None) else None
            autocast_ctx = get_autocast() if cfg.USE_AMP else get_autocast_disabled()
            with autocast_ctx:
                mech_logits, nonmech_logits, ac50_pred, _, _, _ = branch_forward(
                    model, smiles, protocol_idx, batch, device, h_chem_cache=cache
                )
            p_mech = torch.softmax(mech_logits.float(), dim=1)
            p_nonmech = torch.softmax(nonmech_logits.float(), dim=1)
            B = p_mech.size(0)
            mech_pred = mech_logits.argmax(dim=1)
            nonmech_cls_pred = nonmech_logits.argmax(dim=1)
            bm = branch_is_mech == 1
            bn = branch_is_mech == 0
            bunk = branch_is_mech < 0
            p_active_t = torch.zeros(B, device=device, dtype=p_mech.dtype)
            p_active_t[bm] = p_mech[bm, 0] + p_mech[bm, 1]
            p_active_t[bn] = p_nonmech[bn, NONMECH_CLASS_ACTIVE]
            p_active_t[bunk] = 0.5
            act_branch = torch.full((B,), -1, device=device, dtype=torch.long)
            act_branch[bm] = (mech_pred[bm] < 2).long()
            act_branch[bn] = torch.where(
                nonmech_cls_pred[bn] == NONMECH_CLASS_ACTIVE,
                torch.ones_like(nonmech_cls_pred[bn]),
                torch.where(
                    nonmech_cls_pred[bn] == NONMECH_CLASS_INACTIVE,
                    torch.zeros_like(nonmech_cls_pred[bn]),
                    torch.full_like(nonmech_cls_pred[bn], -1),
                ),
            )
            if thr is None:
                act_pred = act_branch
            else:
                act_pred = torch.full((B,), -1, device=device, dtype=torch.long)
                known = bm | bn
                act_pred[known] = (p_active_t[known] >= float(thr)).long()

            outcome_label_all.extend(ot.cpu().numpy().tolist())
            smiles_all.extend(smiles)
            protocol_names_all.extend(batch["protocol_names"])
            ap = ac50_pred.detach().float().cpu().numpy()
            if omit_ac50_pred:
                ap = np.full_like(ap, np.nan, dtype=np.float64)
            ac50_pred_all.append(ap)
            ac50_obs_all.append(ac50_log.detach().float().cpu().numpy())
            activity_true_all.extend(act_lab.cpu().numpy().tolist())
            activity_pred_all.extend(act_pred.cpu().numpy().tolist())
            p_active_all.append(p_active_t.detach().cpu().numpy())
            mech_true_all.extend(mech_lab.cpu().numpy().tolist())
            mech_pred_all.extend(mech_pred.cpu().numpy().tolist())
            nonmech_true_all.extend(nonmech2_lab.cpu().numpy().tolist())
            nonmech_pred_all.extend(nonmech_cls_pred.cpu().numpy().tolist())
            branch_all.extend(branch_is_mech.cpu().numpy().tolist())
            if return_softmax_probs:
                p_mech_np = p_mech.detach().float().cpu().numpy().astype(np.float64)
                p_nonmech_np = p_nonmech.detach().float().cpu().numpy().astype(np.float64)
                branch_np = branch_is_mech.detach().cpu().numpy().astype(np.int64)
                for i in range(B):
                    if branch_np[i] == 1:
                        branch_softmax_rows.append(p_mech_np[i].copy())
                    elif branch_np[i] == 0:
                        branch_softmax_rows.append(p_nonmech_np[i].copy())
                    else:
                        branch_softmax_rows.append(None)
                cas_all.extend(str(x) for x in batch.get("cas", [""] * B))
                sample_name_all.extend(str(x) for x in batch.get("sample_name", [""] * B))

    if not smiles_all:
        return _empty_branch_eval_result(split_name)
    ac50_pred_all = np.concatenate(ac50_pred_all, axis=0)
    ac50_obs_all = np.concatenate(ac50_obs_all, axis=0)
    p_active_all = np.concatenate(p_active_all, axis=0)
    branch_arr = np.asarray(branch_all, dtype=np.int64)
    mech_pred_arr = np.asarray(mech_pred_all, dtype=np.int64)
    nonmech_pred_arr = np.asarray(nonmech_pred_all, dtype=np.int64)
    # Branch-conditioned head outputs: ignore argmax from the head that does not apply to this assay Mode.
    mech_pred_arr = np.where(branch_arr == 1, mech_pred_arr, -1)
    nonmech_pred_arr = np.where(branch_arr == 0, nonmech_pred_arr, -1)
    branch_softmax = None
    cas_list = sample_list = None
    if return_softmax_probs and branch_softmax_rows:
        branch_softmax = list(branch_softmax_rows)
        cas_list = list(cas_all)
        sample_list = list(sample_name_all)
    return BranchEvalResult(
        split_name=split_name,
        smiles=[str(s) for s in smiles_all],
        protocol_names=[str(p) for p in protocol_names_all],
        outcome_label=np.asarray(outcome_label_all, dtype=np.int64),
        activity_true=np.asarray(activity_true_all, dtype=np.int64),
        activity_pred=np.asarray(activity_pred_all, dtype=np.int64),
        p_active=p_active_all.astype(np.float64),
        branch_is_mech=branch_arr,
        mech_true=np.asarray(mech_true_all, dtype=np.int64),
        mech_pred=mech_pred_arr,
        nonmech_true=np.asarray(nonmech_true_all, dtype=np.int64),
        nonmech_pred=nonmech_pred_arr,
        ac50_pred=ac50_pred_all,
        ac50_obs=ac50_obs_all,
        branch_softmax=branch_softmax,
        cas=cas_list,
        sample_name=sample_list,
    )


def compute_branch_diagnostic_metrics(
    activity_true,
    activity_pred,
    p_active,
    mech_true,
    mech_pred,
    branch_is_mech=None,
    nonmech_true=None,
    nonmech_pred=None,
):
    at = np.asarray(activity_true).ravel()
    ap = np.asarray(activity_pred).ravel()
    ps = np.asarray(p_active, dtype=np.float64).ravel()
    mt = np.asarray(mech_true).ravel()
    mp = np.asarray(mech_pred).ravel()
    br = np.asarray(branch_is_mech).ravel() if branch_is_mech is not None else None
    if br is not None and br.shape[0] != at.shape[0]:
        br = None
    nan6 = {
        "activity_precision_inactive": np.nan,
        "activity_recall_inactive": np.nan,
        "activity_f1_inactive": np.nan,
        "activity_precision_active": np.nan,
        "activity_recall_active": np.nan,
        "activity_f1_active": np.nan,
        "activity_support_inactive": np.nan,
        "activity_support_active": np.nan,
    }
    nan9 = {
        "mech_precision_agonist": np.nan,
        "mech_recall_agonist": np.nan,
        "mech_f1_agonist": np.nan,
        "mech_precision_antagonist": np.nan,
        "mech_recall_antagonist": np.nan,
        "mech_f1_antagonist": np.nan,
        "mech_precision_inactive": np.nan,
        "mech_recall_inactive": np.nan,
        "mech_f1_inactive": np.nan,
        "mech_support_agonist": np.nan,
        "mech_support_antagonist": np.nan,
        "mech_support_inactive": np.nan,
    }
    nan_nonmech = {
        "nonmech_precision_active": np.nan,
        "nonmech_recall_active": np.nan,
        "nonmech_f1_active": np.nan,
        "nonmech_precision_inactive": np.nan,
        "nonmech_recall_inactive": np.nan,
        "nonmech_f1_inactive": np.nan,
        "nonmech_support_active": np.nan,
        "nonmech_support_inactive": np.nan,
        "nonmech_branch_2class_f1_macro": np.nan,
    }
    out = {
        "activity_acc": np.nan,
        "activity_f1_binary": np.nan,
        "activity_auroc": np.nan,
        "mech_branch_3class_acc": np.nan,
        "mech_branch_3class_f1_macro": np.nan,
        "nonmech_head_acc": np.nan,
        "nonmech_head_f1_binary": np.nan,
        "nonmech_head_support": np.nan,
        **nan6,
        **nan9,
        **nan_nonmech,
    }
    m_bin = (at >= 0) & (at <= 1)
    if m_bin.sum() == 0:
        return out
    atb, apb, psb = at[m_bin], ap[m_bin], ps[m_bin]
    out["activity_acc"] = float(accuracy_score(atb, apb))
    out["activity_f1_binary"] = float(f1_score(atb, apb, pos_label=1, average="binary", zero_division=0))
    try:
        out["activity_auroc"] = float(roc_auc_score(atb, psb))
    except ValueError:
        out["activity_auroc"] = float("nan")
    prec_a, rec_a, f1_a, sup_a = precision_recall_fscore_support(
        atb, apb, labels=[0, 1], average=None, zero_division=0
    )
    out["activity_precision_inactive"] = float(prec_a[0])
    out["activity_recall_inactive"] = float(rec_a[0])
    out["activity_f1_inactive"] = float(f1_a[0])
    out["activity_precision_active"] = float(prec_a[1])
    out["activity_recall_active"] = float(rec_a[1])
    out["activity_f1_active"] = float(f1_a[1])
    out["activity_support_inactive"] = float(sup_a[0])
    out["activity_support_active"] = float(sup_a[1])

    # Mechanism branch: 3-class (0=agonist, 1=antagonist, 2=inactive); Mode-mismatch / cytotoxic → -1.
    if br is None:
        m_mech3 = m_bin & (mt >= 0) & (mt <= 2) & (mp >= 0) & (mp <= 2)
    else:
        m_mech3 = (br == 1) & (mt >= 0) & (mt <= 2) & (mp >= 0) & (mp <= 2)
    if m_mech3.sum() > 0:
        mtrue, mpred = mt[m_mech3], mp[m_mech3]
        labels_mech = [0, 1, 2]
        out["mech_branch_3class_acc"] = float(accuracy_score(mtrue, mpred))
        out["mech_branch_3class_f1_macro"] = mc.support_aware_macro_f1(
            mtrue, mpred, labels_mech
        )
        prec_m, rec_m, f1_m, sup_m = precision_recall_fscore_support(
            mtrue, mpred, labels=labels_mech, average=None, zero_division=0
        )
        out["mech_precision_agonist"] = float(prec_m[0]) if len(prec_m) > 0 else np.nan
        out["mech_recall_agonist"] = float(rec_m[0]) if len(rec_m) > 0 else np.nan
        out["mech_f1_agonist"] = float(f1_m[0]) if len(f1_m) > 0 else np.nan
        out["mech_precision_antagonist"] = float(prec_m[1]) if len(prec_m) > 1 else np.nan
        out["mech_recall_antagonist"] = float(rec_m[1]) if len(rec_m) > 1 else np.nan
        out["mech_f1_antagonist"] = float(f1_m[1]) if len(f1_m) > 1 else np.nan
        out["mech_ag_ant_f1"] = mech_ag_ant_f1_from_label_arrays(mtrue, mpred)
        out["mech_precision_inactive"] = float(prec_m[2]) if len(prec_m) > 2 else np.nan
        out["mech_recall_inactive"] = float(rec_m[2]) if len(rec_m) > 2 else np.nan
        out["mech_f1_inactive"] = float(f1_m[2]) if len(f1_m) > 2 else np.nan
        out["mech_support_agonist"] = float(sup_m[0]) if len(sup_m) > 0 else np.nan
        out["mech_support_antagonist"] = float(sup_m[1]) if len(sup_m) > 1 else np.nan
        out["mech_support_inactive"] = float(sup_m[2]) if len(sup_m) > 2 else np.nan

    if br is not None and nonmech_true is not None and nonmech_pred is not None:
        nt = np.asarray(nonmech_true).ravel()
        nonmech_pred_arr = np.asarray(nonmech_pred).ravel()
        m_non = (br == 0) & (nt >= 0) & (nt <= 1) & (nonmech_pred_arr >= 0) & (nonmech_pred_arr <= 1)
        if m_non.sum() > 0:
            nt_sub = nt[m_non]
            pred_sub = nonmech_pred_arr[m_non]
            labels_nm = [NONMECH_CLASS_ACTIVE, NONMECH_CLASS_INACTIVE]
            out["nonmech_head_acc"] = float(accuracy_score(nt_sub, pred_sub))
            out["nonmech_branch_2class_f1_macro"] = float(
                f1_score(nt_sub, pred_sub, labels=labels_nm, average="macro", zero_division=0)
            )
            out["nonmech_head_f1_binary"] = float(
                f1_score(
                    nt_sub,
                    pred_sub,
                    pos_label=NONMECH_CLASS_ACTIVE,
                    average="binary",
                    zero_division=0,
                )
            )
            out["nonmech_head_support"] = float(m_non.sum())
            prec_nm, rec_nm, f1_nm, sup_nm = precision_recall_fscore_support(
                nt_sub, pred_sub, labels=labels_nm, average=None, zero_division=0
            )
            out["nonmech_precision_active"] = float(prec_nm[0]) if len(prec_nm) > 0 else np.nan
            out["nonmech_recall_active"] = float(rec_nm[0]) if len(rec_nm) > 0 else np.nan
            out["nonmech_f1_active"] = float(f1_nm[0]) if len(f1_nm) > 0 else np.nan
            out["nonmech_precision_inactive"] = float(prec_nm[1]) if len(prec_nm) > 1 else np.nan
            out["nonmech_recall_inactive"] = float(rec_nm[1]) if len(rec_nm) > 1 else np.nan
            out["nonmech_f1_inactive"] = float(f1_nm[1]) if len(f1_nm) > 1 else np.nan
            out["nonmech_support_active"] = float(sup_nm[0]) if len(sup_nm) > 0 else np.nan
            out["nonmech_support_inactive"] = float(sup_nm[1]) if len(sup_nm) > 1 else np.nan
    return out


def write_branch_diagnostic_report(
    split_name,
    save_dir,
    iteration,
    activity_true,
    activity_pred,
    p_active,
    mech_true,
    mech_pred,
    branch_is_mech=None,
    nonmech_true=None,
    nonmech_pred=None,
):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / f"{split_name}_branch_diagnostics_iter{iteration}.txt"
    at = np.asarray(activity_true).ravel()
    ap = np.asarray(activity_pred).ravel()
    ps = np.asarray(p_active, dtype=np.float64).ravel()
    mt = np.asarray(mech_true).ravel()
    mp = np.asarray(mech_pred).ravel()
    br = np.asarray(branch_is_mech).ravel() if branch_is_mech is not None else None
    nt = np.asarray(nonmech_true).ravel() if nonmech_true is not None else None
    nonmech_pred_arr = np.asarray(nonmech_pred).ravel() if nonmech_pred is not None else None
    if br is not None and br.shape[0] != at.shape[0]:
        br = None
    if nt is not None and nt.shape[0] != at.shape[0]:
        nt = None
    if nonmech_pred_arr is not None and nonmech_pred_arr.shape[0] != at.shape[0]:
        nonmech_pred_arr = None
    lines = [
        f"{split_name.upper()} — BRANCH DIAGNOSTICS (iter {iteration})",
        "=" * 70,
        "",
        "1) BINARY ACTIVITY — inactive vs active (derived from branch heads: p_active; no separate top-level head)",
        "-" * 70,
        "",
    ]
    m_bin = (at >= 0) & (at <= 1)
    if m_bin.sum() == 0:
        lines.append("(no rows with valid activity labels)\n")
    else:
        atb, apb = at[m_bin], ap[m_bin]
        lines.append(classification_report(atb, apb, labels=[0, 1], target_names=["inactive", "active"], digits=4, zero_division=0))
        cm = confusion_matrix(atb, apb, labels=[0, 1])
        lines.append("\nConfusion (rows=true, cols=pred):\n")
        lines.append(f"{'':12s} {'inactive':>12s} {'active':>12s}\n")
        for i, name in enumerate(["inactive", "active"]):
            lines.append(f"{name:12s} {cm[i, 0]:12d} {cm[i, 1]:12d}\n")
    mech_names = ["agonist", "antagonist", "inactive"]
    lines.extend(["", "2) MECHANISM HEAD — 3-class (mechanism Mode; labels 0–2; cytotoxic not supervised)", "-" * 70, ""])
    if br is None:
        m_mech3 = m_bin & (mt >= 0) & (mt <= 2) & (mp >= 0) & (mp <= 2)
    else:
        m_mech3 = (br == 1) & (mt >= 0) & (mt <= 2) & (mp >= 0) & (mp <= 2)
    if m_mech3.sum() == 0:
        lines.append("(no mechanism-branch rows with valid 3-class labels)\n")
    else:
        mtrue, mpred = mt[m_mech3], mp[m_mech3]
        report_m, _ = mc.support_aware_multiclass_report(
            mtrue,
            mpred,
            candidate_labels=[0, 1, 2],
            target_names=mech_names,
            digits=4,
        )
        lines.append(report_m)
        cm2 = confusion_matrix(mtrue, mpred, labels=[0, 1, 2])
        lines.append("\nConfusion (rows=true, cols=pred):\n")
        lines.append(f"{'':12s}" + "".join(f"{n:>12s}" for n in mech_names) + "\n")
        for i, name in enumerate(mech_names):
            lines.append(f"{name:12s}" + "".join(f"{cm2[i, j]:12d}" for j in range(3)) + "\n")
    lines.extend(["", "3) NON-MECHANISM HEAD — assays with Mode on non-mechanism branch (2-class head)", "-" * 70, ""])
    if br is None or nt is None or nonmech_pred_arr is None:
        lines.append("(branch_is_mech / nonmech labels not provided; skipped)\n")
    else:
        m_non = (br == 0) & (nt >= 0) & (nt <= 1) & (nonmech_pred_arr >= 0) & (nonmech_pred_arr <= 1)
        if m_non.sum() == 0:
            lines.append("(no rows with valid non-mechanism head labels)\n")
        else:
            tnv, pnv = nt[m_non], nonmech_pred_arr[m_non]
            lines.append(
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
            lines.append("\nConfusion (rows=true, cols=pred):\n")
            lines.append(f"{'':12s} {'active':>12s} {'inactive':>12s}\n")
            for i, name in enumerate(["active", "inactive"]):
                lines.append(f"{name:12s} {cm3[i, 0]:12d} {cm3[i, 1]:12d}\n")
    with open(path, "w") as f:
        for s in lines:
            f.write(s if s.endswith("\n") else s + "\n")
    logging.info("Wrote %s classification report + confusion matrices: %s", split_name, path)
    return path


def _empty_test_label_pool() -> dict:
    return {"act_yt": [], "act_yp": [], "mech_yt": [], "mech_yp": [], "nm_yt": [], "nm_yp": []}


def _append_test_pool_labels(pool: dict, test_ev, activity_pred) -> None:
    """Accumulate test y_true/y_pred across MC iters for a pooled classification report."""
    br = np.asarray(test_ev.branch_is_mech).ravel()
    mt = np.asarray(test_ev.mech_true).ravel()
    mp = np.asarray(test_ev.mech_pred).ravel()
    at = np.asarray(test_ev.activity_true).ravel()
    ap = np.asarray(activity_pred).ravel()
    nt = np.asarray(test_ev.nonmech_true).ravel()
    np_ = np.asarray(test_ev.nonmech_pred).ravel()

    m_bin = (at >= 0) & (at <= 1)
    if m_bin.any():
        pool["act_yt"].append(at[m_bin])
        pool["act_yp"].append(ap[m_bin])

    m_mech = (br == 1) & (mt >= 0) & (mt <= 2) & (mp >= 0) & (mp <= 2)
    if m_mech.any():
        pool["mech_yt"].append(mt[m_mech])
        pool["mech_yp"].append(mp[m_mech])

    m_nm = (br == 0) & (nt >= 0) & (nt <= 1) & (np_ >= 0) & (np_ <= 1)
    if m_nm.any():
        pool["nm_yt"].append(nt[m_nm])
        pool["nm_yp"].append(np_[m_nm])


def write_test_mc_pooled_classification_report(
    result_dir: Path,
    pool: dict,
    *,
    single_protocol: Optional[str] = None,
    n_mc: int = 0,
) -> Path:
    """Write pooled test classification reports + confusion matrices across MC test splits.

    Also writes ``test_mc_averaged_confusion_matrices.txt`` with element-wise mean±std of
    per-iteration confusion matrices (true average over MC runs).

    Rows in the pooled report are concatenated across iterations (different SMILES holds each iter).
    """
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    path = result_dir / "test_mc_pooled_classification_report.txt"
    avg_path = result_dir / "test_mc_averaged_confusion_matrices.txt"
    proto_line = (
        f"BRANCH_SINGLE_PROTOCOL={single_protocol!r}"
        if single_protocol
        else "BRANCH_SINGLE_PROTOCOL=None (pan-protocol / custom pool)"
    )
    lines = [
        "TEST — POOLED CLASSIFICATION REPORT (concatenated across MC iteration test splits)",
        "=" * 78,
        f"n_mc_iterations={n_mc}",
        proto_line,
        "",
        "Caveat: each MC iter has its own disjoint test SMILES; metrics below pool those rows.",
        "For mean±std confusion matrices over MC iters, see test_mc_averaged_confusion_matrices.txt",
        "Per-iteration detail: test_branch_diagnostics_iter*.txt (if WRITE_BRANCH_DIAGNOSTICS_TXT=True)",
        "",
    ]
    avg_lines = [
        "TEST — AVERAGED CONFUSION MATRICES ACROSS MC ITERATIONS",
        "=" * 78,
        f"n_mc_iterations={n_mc}",
        proto_line,
        "",
        "Each MC iter contributes one confusion matrix on that iter's test split.",
        "Below: element-wise mean ± std of those matrices (rows=true, cols=pred).",
        "Counts are average cells per iter (not concatenated totals).",
        "",
    ]

    def _fmt_cm_int(cm: np.ndarray, names) -> List[str]:
        out = [f"{'':14s}" + "".join(f"{n:>12s}" for n in names) + "\n"]
        for i, name in enumerate(names):
            out.append(f"{name:14s}" + "".join(f"{int(cm[i, j]):12d}" for j in range(len(names))) + "\n")
        return out

    def _fmt_cm_mean_std(mean_cm: np.ndarray, std_cm: np.ndarray, names) -> List[str]:
        out = [f"{'':14s}" + "".join(f"{n:>16s}" for n in names) + "\n"]
        for i, name in enumerate(names):
            cells = []
            for j in range(len(names)):
                cells.append(f"{mean_cm[i, j]:7.2f}±{std_cm[i, j]:<6.2f}")
            out.append(f"{name:14s}" + "".join(f"{c:>16s}" for c in cells) + "\n")
        return out

    def _section(title: str, yt_list, yp_list, labels, names, *, support_aware=False) -> None:
        lines.extend([title, "-" * 78, ""])
        avg_lines.extend([title, "-" * 78, ""])
        if not yt_list:
            lines.append("(no rows)\n")
            avg_lines.append("(no rows)\n")
            return
        yt = np.concatenate(yt_list)
        yp = np.concatenate(yp_list)
        if support_aware:
            report_text, _ = mc.support_aware_multiclass_report(
                yt,
                yp,
                candidate_labels=labels,
                target_names=names,
                digits=4,
            )
            lines.append(report_text)
        else:
            lines.append(
                classification_report(
                    yt, yp, labels=labels, target_names=list(names), digits=4, zero_division=0
                )
            )
        cm = confusion_matrix(yt, yp, labels=labels)
        lines.append("\nConfusion matrix — concatenated counts (rows=true, cols=pred):\n")
        lines.extend(_fmt_cm_int(cm, names))
        lines.append("")

        per_iter = [
            confusion_matrix(np.asarray(a).ravel(), np.asarray(b).ravel(), labels=labels).astype(np.float64)
            for a, b in zip(yt_list, yp_list)
        ]
        stack = np.stack(per_iter, axis=0)
        mean_cm = stack.mean(axis=0)
        std_cm = stack.std(axis=0, ddof=0)
        n_iters_used = int(stack.shape[0])
        avg_lines.append(f"n_iters_with_rows={n_iters_used}\n")
        avg_lines.append("Mean ± std confusion matrix (rows=true, cols=pred):\n")
        avg_lines.extend(_fmt_cm_mean_std(mean_cm, std_cm, names))
        avg_lines.append("\nMean only (rounded):\n")
        avg_lines.extend(_fmt_cm_int(np.rint(mean_cm), names))
        avg_lines.append("")

        lines.append(f"Mean ± std confusion matrix across {n_iters_used} MC iters:\n")
        lines.extend(_fmt_cm_mean_std(mean_cm, std_cm, names))
        lines.append("")

    _section(
        "1) BINARY ACTIVITY (inactive vs active)",
        pool.get("act_yt") or [],
        pool.get("act_yp") or [],
        [0, 1],
        ["inactive", "active"],
    )
    _section(
        "2) MECHANISM HEAD (agonist / antagonist / inactive)",
        pool.get("mech_yt") or [],
        pool.get("mech_yp") or [],
        [0, 1, 2],
        ["agonist", "antagonist", "inactive"],
        support_aware=True,
    )
    _section(
        "3) NON-MECHANISM HEAD (active / inactive; head labels 0=active, 1=inactive)",
        pool.get("nm_yt") or [],
        pool.get("nm_yp") or [],
        [0, 1],
        ["active", "inactive"],
    )

    path.write_text("".join(s if s.endswith("\n") else s + "\n" for s in lines), encoding="utf-8")
    avg_path.write_text("".join(s if s.endswith("\n") else s + "\n" for s in avg_lines), encoding="utf-8")
    logging.info("Wrote pooled test classification report + confusion matrices: %s", path)
    logging.info("Wrote MC-averaged test confusion matrices: %s", avg_path)
    return path


def _make_test_pred_accum():
    return {"y_true": [], "ac50_pred": [], "ac50_obs": [], "ac50_pred_raw": [], "branch_is_mech": []}


def accumulate_test_ac50_mc_rows(accum, test_ev: BranchEvalResult) -> None:
    """Append one MC iteration's test rows for AC50 correlation exports (keyed by SMILES, Protocol_name).

    Operational AC50 pred is reported only when the **applicable** head predicts active (mech: agonist/antagonist, not inactive class 2;
    non-mech: ``NONMECH_CLASS_ACTIVE``); unknown branch → NaN pred.
    """
    br = np.asarray(test_ev.branch_is_mech, dtype=np.int64).ravel()
    mp = np.asarray(test_ev.mech_pred, dtype=np.int64).ravel()
    nm = np.asarray(test_ev.nonmech_pred, dtype=np.int64).ravel()
    for i in range(len(test_ev.smiles)):
        k = (str(test_ev.smiles[i]).strip(), str(test_ev.protocol_names[i]).strip())
        rec = accum[k]
        rec.setdefault("branch_is_mech", [])
        rec["y_true"].append(int(test_ev.outcome_label[i]))
        b = int(br[i])
        rec["branch_is_mech"].append(b)
        if b == 1:
            pred_active = int(mp[i]) in (0, 1)
        elif b == 0:
            pred_active = int(nm[i]) == NONMECH_CLASS_ACTIVE
        else:
            pred_active = False
        ap = float(test_ev.ac50_pred[i])
        if not pred_active:
            rec["ac50_pred"].append(float("nan"))
        else:
            rec["ac50_pred"].append(ap if np.isfinite(ap) else float("nan"))
        rec["ac50_pred_raw"].append(ap if np.isfinite(ap) else float("nan"))
        rec["ac50_obs"].append(float(test_ev.ac50_obs[i]) if np.isfinite(test_ev.ac50_obs[i]) else float("nan"))


def _true_outcome_str_flat(y: int) -> str:
    yi = int(y)
    if 0 <= yi < len(OUTCOME_CANONICAL_ORDER):
        return OUTCOME_CANONICAL_ORDER[yi]
    return "unknown"


def _true_outcome_str_mech3(y: int) -> str:
    """Mechanism-branch reference label (``mech3_label``: 0=agonist, 1=antagonist, 2=inactive)."""
    yi = int(y)
    if 0 <= yi < len(MECH3_CLASS_NAMES):
        return MECH3_CLASS_NAMES[yi]
    return "unknown"


def _true_outcome_str_nonmech(y: int) -> str:
    """Non-mechanism CC2-derived reference (``nonmech2_label``: 0=active, 1=inactive)."""
    yi = int(y)
    if yi == NONMECH_CLASS_ACTIVE:
        return "active"
    if yi == NONMECH_CLASS_INACTIVE:
        return "inactive"
    return "unknown"


def _nonmech_ensemble_pred_from_rec(rec: dict) -> Optional[str]:
    """Argmax of MC-mean non-mech softmax; ``None`` when no predictions accumulated."""
    plist = rec.get("p_nonmech") or []
    if not plist:
        return None
    stack = np.stack(plist, axis=0)
    mean = np.mean(stack, axis=0)
    pred_i = int(np.argmax(mean))
    return "active" if pred_i == NONMECH_CLASS_ACTIVE else "inactive"


def _fmt_prob_mean_sd(vals: np.ndarray) -> str:
    v = np.asarray(vals, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return "nan±nan"
    m = float(np.mean(v))
    s = float(np.std(v, ddof=0)) if v.size > 1 else 0.0
    return f"{m:.4f}±{s:.4f}"


def accumulate_test_branch_prediction_export(
    accum_mech: Dict,
    accum_nonmech: Dict,
    test_ev: BranchEvalResult,
) -> None:
    """Append one MC iteration's test softmax rows for mechanism vs non-mechanism CSV exports."""
    if test_ev.branch_softmax is None:
        return
    n = len(test_ev.smiles)
    casl = test_ev.cas if test_ev.cas is not None else [""] * n
    snl = test_ev.sample_name if test_ev.sample_name is not None else [""] * n
    for i in range(n):
        br = int(test_ev.branch_is_mech[i])
        key = (str(test_ev.smiles[i]).strip(), str(test_ev.protocol_names[i]).strip())
        ot = int(test_ev.outcome_label[i])
        mt = int(test_ev.mech_true[i])
        nt = int(test_ev.nonmech_true[i])
        probs_i = test_ev.branch_softmax[i]
        if br == 1:
            rec = accum_mech[key]
            if probs_i is None:
                continue
            rec["p_mech"].append(np.asarray(probs_i, dtype=np.float64).copy())
            if rec.get("branch_true") is None:
                rec["branch_true"] = mt
            if rec.get("outcome_true") is None:
                rec["outcome_true"] = ot
                rec["cas"] = casl[i] if i < len(casl) else ""
                rec["sample_name"] = snl[i] if i < len(snl) else ""
        elif br == 0:
            rec = accum_nonmech[key]
            if probs_i is None:
                continue
            rec["p_nonmech"].append(np.asarray(probs_i, dtype=np.float64).copy())
            if rec.get("branch_true") is None:
                rec["branch_true"] = nt
            if rec.get("outcome_true") is None:
                rec["outcome_true"] = ot
                rec["cas"] = casl[i] if i < len(casl) else ""
                rec["sample_name"] = snl[i] if i < len(snl) else ""


def write_branch_test_prediction_mc_csvs(
    accum_mech: Dict,
    accum_nonmech: Dict,
    result_dir: Path,
    *,
    mechanism_filename: str = "branch_test_predictions_mechanism_mc_ensemble.csv",
    nonmechanism_filename: str = "branch_test_predictions_nonmechanism_mc_ensemble.csv",
    log_label: str = "test",
) -> None:
    """Write per-branch prediction tables (mean±std of softmax over MC iters where each pair was evaluated)."""
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    mech_path = result_dir / mechanism_filename
    non_path = result_dir / nonmechanism_filename
    mech_header = [
        "CAS",
        "Sample_name",
        "SMILES",
        "Protocol_name",
        "True_outcome",
        "Predicted_outcome",
        "Prob_agonist",
        "Prob_antagonist",
        "Prob_inactive",
    ]
    non_header = [
        "CAS",
        "Sample_name",
        "SMILES",
        "Protocol_name",
        "True_outcome",
        "Predicted_outcome",
        "Prob_active",
        "Prob_inactive",
    ]
    rows_m = []
    for (smi, proto), rec in accum_mech.items():
        plist = rec.get("p_mech") or []
        if not plist:
            continue
        stack = np.stack(plist, axis=0)
        mean = np.mean(stack, axis=0)
        pred_i = int(np.argmax(mean))
        pred_name = MECH3_CLASS_NAMES[pred_i]
        rows_m.append(
            {
                "CAS": rec.get("cas", "") or "",
                "Sample_name": rec.get("sample_name", "") or "",
                "SMILES": smi,
                "Protocol_name": proto,
                "True_outcome": _true_outcome_str_mech3(
                    rec.get("branch_true", rec.get("outcome_true", -1))
                ),
                "Predicted_outcome": pred_name,
                "Prob_agonist": _fmt_prob_mean_sd(stack[:, 0]),
                "Prob_antagonist": _fmt_prob_mean_sd(stack[:, 1]),
                "Prob_inactive": _fmt_prob_mean_sd(stack[:, 2]),
            }
        )
    rows_m.sort(key=lambda r: (r["Protocol_name"], r["SMILES"]))
    with open(mech_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(mech_header)
        for r in rows_m:
            w.writerow(
                [
                    r["CAS"],
                    r["Sample_name"],
                    r["SMILES"],
                    r["Protocol_name"],
                    r["True_outcome"],
                    r["Predicted_outcome"],
                    r["Prob_agonist"],
                    r["Prob_antagonist"],
                    r["Prob_inactive"],
                ]
            )
    rows_n = []
    for (smi, proto), rec in accum_nonmech.items():
        plist = rec.get("p_nonmech") or []
        if not plist:
            continue
        stack = np.stack(plist, axis=0)
        mean = np.mean(stack, axis=0)
        pred_i = int(np.argmax(mean))
        pred_name = "active" if pred_i == NONMECH_CLASS_ACTIVE else "inactive"
        rows_n.append(
            {
                "CAS": rec.get("cas", "") or "",
                "Sample_name": rec.get("sample_name", "") or "",
                "SMILES": smi,
                "Protocol_name": proto,
                "True_outcome": _true_outcome_str_nonmech(rec.get("branch_true", -1)),
                "Predicted_outcome": pred_name,
                "Prob_active": _fmt_prob_mean_sd(stack[:, NONMECH_CLASS_ACTIVE]),
                "Prob_inactive": _fmt_prob_mean_sd(stack[:, NONMECH_CLASS_INACTIVE]),
            }
        )
    rows_n.sort(key=lambda r: (r["Protocol_name"], r["SMILES"]))
    with open(non_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(non_header)
        for r in rows_n:
            w.writerow(
                [
                    r["CAS"],
                    r["Sample_name"],
                    r["SMILES"],
                    r["Protocol_name"],
                    r["True_outcome"],
                    r["Predicted_outcome"],
                    r["Prob_active"],
                    r["Prob_inactive"],
                ]
            )
    logging.info(
        "Wrote %s prediction CSVs (MC mean±std of softmax): %s (%s mech rows), %s (%s non-mech rows)",
        log_label,
        mech_path,
        f"{len(rows_m):,}",
        non_path,
        f"{len(rows_n):,}",
    )
    if log_label == "test":
        write_mech_nonmech_active_protocol_counts_csv(accum_mech, accum_nonmech, result_dir)


def write_mech_nonmech_active_protocol_counts_csv(
    accum_mech: Dict,
    accum_nonmech: Dict,
    result_dir: Path,
    *,
    filename: str = "branch_mech_to_nonmech_active_protocol_counts.csv",
) -> None:
    """Per (SMILES, mechanism protocol): fraction of non-mech protocols CC2-true vs predicted active."""
    result_dir = Path(result_dir)
    true_active_by_smiles: Dict[str, int] = defaultdict(int)
    true_labeled_by_smiles: Dict[str, int] = defaultdict(int)
    pred_active_by_smiles: Dict[str, int] = defaultdict(int)
    pred_rows_by_smiles: Dict[str, int] = defaultdict(int)
    for (smi, _proto), rec in accum_nonmech.items():
        bt_raw = rec.get("branch_true")
        if bt_raw is not None:
            bt = int(bt_raw)
            if bt == NONMECH_CLASS_ACTIVE:
                true_active_by_smiles[smi] += 1
                true_labeled_by_smiles[smi] += 1
            elif bt == NONMECH_CLASS_INACTIVE:
                true_labeled_by_smiles[smi] += 1
        pred_name = _nonmech_ensemble_pred_from_rec(rec)
        if pred_name is None:
            continue
        pred_rows_by_smiles[smi] += 1
        if pred_name == "active":
            pred_active_by_smiles[smi] += 1

    header = [
        "SMILES",
        "Mechanism_Protocol_name",
        "Mech_True_outcome",
        "Mech_Predicted_outcome",
        "%_nonmech_true_active",
        "%_nonmech_pred_active",
    ]
    rows_out = []
    for (smi, mech_proto), rec in accum_mech.items():
        plist = rec.get("p_mech") or []
        if not plist:
            continue
        stack = np.stack(plist, axis=0)
        mean = np.mean(stack, axis=0)
        pred_i = int(np.argmax(mean))
        n_true_labeled = true_labeled_by_smiles.get(smi, 0)
        n_pred = pred_rows_by_smiles.get(smi, 0)
        rows_out.append(
            {
                "SMILES": smi,
                "Mechanism_Protocol_name": mech_proto,
                "Mech_True_outcome": _true_outcome_str_mech3(
                    rec.get("branch_true", rec.get("outcome_true", -1))
                ),
                "Mech_Predicted_outcome": MECH3_CLASS_NAMES[pred_i],
                "%_nonmech_true_active": _fmt_pct(
                    true_active_by_smiles.get(smi, 0), n_true_labeled
                ),
                "%_nonmech_pred_active": _fmt_pct(pred_active_by_smiles.get(smi, 0), n_pred),
            }
        )
    rows_out.sort(key=lambda r: (r["Mechanism_Protocol_name"], r["SMILES"]))
    out_path = result_dir / filename
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows_out:
            w.writerow([r[c] for c in header])
    logging.info(
        "Wrote mech→non-mech active %% summary: %s (%s mechanism rows)",
        out_path,
        f"{len(rows_out):,}",
    )


def _fmt_pct(numer: int, denom: int) -> str:
    if denom <= 0:
        return ""
    return f"{100.0 * float(numer) / float(denom):.1f}"


def _flatten_test_ac50_long(accum):
    """One row per (SMILES, Protocol, MC iter) with finite pred & observed AC50 (log scale)."""
    rows = []
    for (smi, proto), rec in accum.items():
        assert len(rec["branch_is_mech"]) == len(rec["y_true"]), (
            "Invariant broken: branch_is_mech and y_true must have the same number of MC entries "
            f"for {(smi, proto)!r}"
        )
        n = len(rec["ac50_pred"])
        for j in range(n):
            p = rec["ac50_pred"][j]
            o = rec["ac50_obs"][j]
            if not (np.isfinite(p) and np.isfinite(o)):
                continue
            br_j = rec["branch_is_mech"][j]
            rows.append(
                {
                    "SMILES": smi,
                    "Protocol_name": proto,
                    "mc_iter": j,
                    "branch_is_mech": int(br_j),
                    "true_outcome_label": int(rec["y_true"][j]),
                    "ac50_pred": float(p),
                    "ac50_observed": float(o),
                }
            )
    return pd.DataFrame(rows)


def _flatten_test_ac50_long_oracle_true_active(accum):
    """True outcome 1–3, finite obs, raw head output (ignores activity/outcome gate). Head-quality diagnostic."""
    rows = []
    for (smi, proto), rec in accum.items():
        raw_list = rec.get("ac50_pred_raw", [])
        n = len(rec["y_true"])
        for j in range(n):
            yt = int(rec["y_true"][j])
            if yt not in (1, 2, 3):
                continue
            o = rec["ac50_obs"][j]
            p = raw_list[j] if j < len(raw_list) else float("nan")
            if not (np.isfinite(p) and np.isfinite(o)):
                continue
            rows.append(
                {
                    "SMILES": smi,
                    "Protocol_name": proto,
                    "mc_iter": j,
                    "true_outcome_label": yt,
                    "ac50_pred": float(p),
                    "ac50_observed": float(o),
                }
            )
    return pd.DataFrame(rows)


def _pearson_r_ac50(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2:
        return float("nan")
    if np.std(x, ddof=0) < 1e-12 or np.std(y, ddof=0) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def _r2_ac50(y_true, y_pred):
    from sklearn.metrics import r2_score

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.size < 2:
        return float("nan")
    return float(r2_score(y_true, y_pred))


def _ac50_global_regression_metrics(y_obs: np.ndarray, y_pred: np.ndarray):
    """Pooled metrics on log10 AC50; primary baseline for ‘how good is AC50 head’."""
    y_obs = np.asarray(y_obs, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    m = np.isfinite(y_obs) & np.isfinite(y_pred)
    y_obs, y_pred = y_obs[m], y_pred[m]
    n = int(y_obs.size)
    out = {"n_pairs": n, "pearson_r": float("nan"), "r2": float("nan"), "mae_log10": float("nan"), "rmse_log10": float("nan")}
    if n == 0:
        return out
    out["mae_log10"] = float(np.mean(np.abs(y_obs - y_pred)))
    out["rmse_log10"] = float(np.sqrt(np.mean((y_obs - y_pred) ** 2)))
    if n >= 2:
        out["pearson_r"] = _pearson_r_ac50(y_pred, y_obs)
        out["r2"] = _r2_ac50(y_obs, y_pred)
    return out


def save_ac50_correlation_by_chemical_and_protocol(
    accum,
    result_dir: Path,
    true_active_only: bool = False,
    min_pairs_group: int = 5,
):
    """Pearson r and R² of pred vs observed AC50, grouped by SMILES and by Protocol_name.

    Uses all MC test evaluations: each chem×protocol×iter contributes one (pred, obs) if both finite.
    If true_active_only, keep operational rows where true outcome is agonist/antagonist/cytotoxic (1–3).

    **Operational** pooled metrics: finite pred & obs where the model predicted active (inactive → AC50 pred NaN).
    **Oracle** pooled metrics: true actives (1–3) with finite obs, using raw ``head_ac50`` output (ignores gate) —
    isolates head/regression quality vs activity-head mistakes.

    Per-SMILES groups pool multiple protocols; per-protocol pools many chemistries. Groups with fewer than
    ``min_pairs_group`` pairs get NaN for r and R².
    """
    result_dir = Path(result_dir)
    long_df = _flatten_test_ac50_long(accum)
    long_oracle = _flatten_test_ac50_long_oracle_true_active(accum)
    if long_df.empty and long_oracle.empty:
        logging.warning("No finite AC50 pairs for correlation reports; writing empty CSVs.")
        empty = pd.DataFrame()
        empty.to_csv(result_dir / "branch_ac50_pearson_r2_by_SMILES.csv", index=False)
        empty.to_csv(result_dir / "branch_ac50_pearson_r2_by_protocol.csv", index=False)
        return
    if not long_df.empty and true_active_only:
        long_df = long_df.loc[long_df["true_outcome_label"].isin([1, 2, 3])].copy()

    glob_op = (
        _ac50_global_regression_metrics(long_df["ac50_observed"].values, long_df["ac50_pred"].values)
        if not long_df.empty
        else _ac50_global_regression_metrics(np.array([]), np.array([]))
    )
    glob_oracle = (
        _ac50_global_regression_metrics(long_oracle["ac50_observed"].values, long_oracle["ac50_pred"].values)
        if not long_oracle.empty
        else _ac50_global_regression_metrics(np.array([]), np.array([]))
    )

    def _fmt_ac50(x):
        try:
            xf = float(x)
        except (TypeError, ValueError):
            return "nan"
        return f"{xf:.4f}" if math.isfinite(xf) else "nan"

    gtxt_op = (
        f"[Operational — pred active gate] AC50 (log10) pooled: n={glob_op['n_pairs']}, "
        f"Pearson_r={_fmt_ac50(glob_op['pearson_r'])}, R2={_fmt_ac50(glob_op['r2'])}, "
        f"MAE={_fmt_ac50(glob_op['mae_log10'])}, RMSE={_fmt_ac50(glob_op['rmse_log10'])}"
    )
    gtxt_or = (
        f"[Oracle — true actives 1–3, raw head] AC50 (log10) pooled: n={glob_oracle['n_pairs']}, "
        f"Pearson_r={_fmt_ac50(glob_oracle['pearson_r'])}, R2={_fmt_ac50(glob_oracle['r2'])}, "
        f"MAE={_fmt_ac50(glob_oracle['mae_log10'])}, RMSE={_fmt_ac50(glob_oracle['rmse_log10'])}"
    )
    logging.info(gtxt_op)
    logging.info(gtxt_or)
    note = (
        "\n\nNote: Operational rows only count when the model predicted active on that MC draw (gated). "
        "Oracle rows use raw head output on all true actives with finite obs — use this to judge Phase 2b fit. "
        "If oracle is good but operational is poor, fix activity threshold / classification; if both are poor, "
        "use BRANCH_AC50=\"joint\" in Phase 2 or tune LEARNING_RATE for Phase 2b.\n"
    )
    (result_dir / "branch_ac50_global_metrics.txt").write_text(
        gtxt_op + "\n" + gtxt_or + note,
        encoding="utf-8",
    )
    row_op = {**glob_op, "scope": "operational_pred_active_gate"}
    row_or = {**glob_oracle, "scope": "oracle_true_active_raw_head"}
    pd.DataFrame([row_op, row_or]).to_csv(result_dir / "branch_ac50_global_metrics.csv", index=False, float_format="%.4f")

    min_g = max(2, int(min_pairs_group))

    if long_df.empty:
        by_smi = pd.DataFrame(columns=["SMILES", "n_pairs", "n_distinct_protocols", "pearson_r", "r2"])
        by_proto = pd.DataFrame(columns=["Protocol_name", "n_pairs", "n_distinct_smiles", "pearson_r", "r2"])
    else:
        rows_smi = []
        for smi, g in long_df.groupby("SMILES", sort=False):
            npairs = len(g)
            if npairs < min_g:
                pr, r2v = float("nan"), float("nan")
            else:
                pr = _pearson_r_ac50(g["ac50_pred"].values, g["ac50_observed"].values)
                r2v = _r2_ac50(g["ac50_observed"].values, g["ac50_pred"].values)
            rows_smi.append(
                {
                    "SMILES": smi,
                    "n_pairs": npairs,
                    "n_distinct_protocols": int(g["Protocol_name"].nunique()),
                    "pearson_r": pr,
                    "r2": r2v,
                }
            )
        by_smi = pd.DataFrame(rows_smi)

        rows_pr = []
        for proto, g in long_df.groupby("Protocol_name", sort=False):
            npairs = len(g)
            if npairs < min_g:
                pr, r2v = float("nan"), float("nan")
            else:
                pr = _pearson_r_ac50(g["ac50_pred"].values, g["ac50_observed"].values)
                r2v = _r2_ac50(g["ac50_observed"].values, g["ac50_pred"].values)
            rows_pr.append(
                {
                    "Protocol_name": proto,
                    "n_pairs": npairs,
                    "n_distinct_smiles": int(g["SMILES"].nunique()),
                    "pearson_r": pr,
                    "r2": r2v,
                }
            )
        by_proto = pd.DataFrame(rows_pr)

        by_smi = by_smi.sort_values("pearson_r", ascending=False, na_position="last")
        by_proto = by_proto.sort_values("pearson_r", ascending=False, na_position="last")

    p_smi = result_dir / "branch_ac50_pearson_r2_by_SMILES.csv"
    p_pr = result_dir / "branch_ac50_pearson_r2_by_protocol.csv"
    by_smi.to_csv(p_smi, index=False, float_format="%.4f")
    by_proto.to_csv(p_pr, index=False, float_format="%.4f")

    n_s = by_smi["pearson_r"].notna().sum()
    n_p = by_proto["pearson_r"].notna().sum()
    logging.info(
        f"Wrote AC50 pred vs obs correlations: {p_smi} ({len(by_smi):,} chemicals, {n_s:,} with finite Pearson r); "
        f"{p_pr} ({len(by_proto):,} protocols, {n_p:,} with finite Pearson r). "
        f"(log10 AC50; pairs = finite pred & obs over MC test draws"
        f"{' ; true-active rows only' if true_active_only else ''}; "
        f"group r/R² only if n_pairs>={min_g}.)"
    )

    long_path = result_dir / "branch_test_ac50_pairs_long.csv"
    long_df.to_csv(long_path, index=False, float_format="%.4f")
    logging.info(f"Wrote long-form AC50 pairs for auditing: {long_path} ({len(long_df):,} rows)")
    if not long_oracle.empty:
        opath = result_dir / "branch_test_ac50_pairs_long_oracle.csv"
        long_oracle.to_csv(opath, index=False, float_format="%.4f")
        logging.info(f"Wrote oracle AC50 pairs (true actives, raw head): {opath} ({len(long_oracle):,} rows)")


def build_protocol_branch_map(full_pool_df: pd.DataFrame) -> Dict[str, int]:
    """One ``branch_is_mech`` per ``Protocol_name`` (0=non-mech, 1=mech, -1=unknown), from labeled pool rows."""
    d = full_pool_df if "branch_is_mech" in full_pool_df.columns else add_branch_labels(full_pool_df.copy())
    out: Dict[str, int] = {}
    for proto, sub in d.groupby("Protocol_name"):
        br = pd.to_numeric(sub["branch_is_mech"], errors="coerce").fillna(-1).astype(int)
        vals = np.unique(br.values)
        if len(vals) > 1:
            logging.warning(
                "Protocol %r has inconsistent branch_is_mech across rows (%s); using first for external routing.",
                proto,
                vals.tolist(),
            )
        out[str(proto)] = int(vals[0])
    return out


def build_protocol_mode_map(full_pool_df: pd.DataFrame) -> Dict[str, str]:
    """One normalized Mode string per ``Protocol_name`` (agonist / antagonist / …)."""
    if full_pool_df is None or len(full_pool_df) == 0 or "Protocol_name" not in full_pool_df.columns:
        return {}
    if "Mode" not in full_pool_df.columns:
        return {}
    out: Dict[str, str] = {}
    for proto, sub in full_pool_df.groupby("Protocol_name"):
        modes = (
            sub["Mode"].fillna("").astype(str).str.strip().str.lower()
            .replace({"nan": "", "none": "", "unknown": ""})
        )
        modes = modes[modes != ""]
        if len(modes) == 0:
            out[str(proto)] = ""
            continue
        vals = modes.value_counts()
        out[str(proto)] = str(vals.index[0])
    return out


def _build_protocol_assay_meta_tensors(
    teacher_cls_df: pd.DataFrame,
    protocol_names: List[str],
    metadata_vocabs: Optional[Dict[str, Dict[str, int]]],
) -> Optional[Dict[str, torch.Tensor]]:
    """CPU tensors (1, n_meta) per protocol for ``assay_meta_idxs`` batching; None if metadata embeddings off."""
    if metadata_vocabs is None:
        return None
    import model as assay_model

    out: Dict[str, torch.Tensor] = {}
    for pname in protocol_names:
        sub = teacher_cls_df[teacher_cls_df["Protocol_name"] == pname]
        if len(sub) == 0:
            continue
        row = sub.iloc[0]
        idxs = []
        for col in mc.ASSAY_METADATA_COLS:
            v = metadata_vocabs[col]
            raw = row[col] if col in row.index else None
            if raw is None or pd.isna(raw):
                idxs.append(assay_model.to_idx(v, "Unknown"))
            else:
                idxs.append(assay_model.to_idx(v, raw))
        out[pname] = torch.tensor(idxs, dtype=torch.long).unsqueeze(0)
    return out


def _external_pred_outcome_string(
    branch: int,
    p_active: float,
    mech_pred: int,
    nonmech_pred: int,
    activity_threshold: Optional[float],
    protocol_mode: str = "",
) -> str:
    """Discrete label for CSV / majority vote; aligned with 3-class mech / 2-class non-mech heads.

    Mechanism: ``MECH3_CLASS_NAMES[mech_pred]`` after optional p_active threshold gate.
    Non-mechanism: ``active`` / ``inactive``.
    """
    if branch == 1:
        if activity_threshold is not None:
            if p_active < float(activity_threshold):
                return "inactive"
        elif int(mech_pred) == 2:
            return "inactive"
        if 0 <= int(mech_pred) < len(MECH3_CLASS_NAMES):
            return MECH3_CLASS_NAMES[int(mech_pred)]
        return "inactive"
    if branch == 0:
        if activity_threshold is not None:
            if p_active < float(activity_threshold):
                return "inactive"
            return "active" if int(nonmech_pred) == NONMECH_CLASS_ACTIVE else "inactive"
        if int(nonmech_pred) == NONMECH_CLASS_INACTIVE:
            return "inactive"
        if int(nonmech_pred) == NONMECH_CLASS_ACTIVE:
            return "active"
        return "inactive"
    return "unknown"


def _make_external_accum():
    return {
        "dtxsid": None,
        "preferred_name": None,
        "smiles": None,
        "protocol_name": None,
        "branch": -1,
        "protocol_mode": "",
        "max_similarity_to_tox21": float("nan"),
        "n_iters": 0,
        "pred_outcome_counts": Counter(),
        "p_ag_mean": 0.0,
        "p_ag_M2": 0.0,
        "p_ant_mean": 0.0,
        "p_ant_M2": 0.0,
        "p_mi_mean": 0.0,
        "p_mi_M2": 0.0,
        "p_nm_active_mean": 0.0,
        "p_nm_active_M2": 0.0,
        "p_nm_inactive_mean": 0.0,
        "p_nm_inactive_M2": 0.0,
    }


def _welford_update(rec: dict, key: str, value: float) -> None:
    # ``n_iters`` must already be incremented to the new count before this is called.
    # Welford online algorithm: new_mean = old_mean + (x - old_mean) / n_new
    n = int(rec["n_iters"])  # new count (post-increment)
    if n <= 0:
        raise RuntimeError(
            f"_welford_update called with n_iters={n}; must be >= 1 — increment rec['n_iters'] before calling."
        )
    mean_key = f"{key}_mean"
    m2_key = f"{key}_M2"
    delta = float(value) - float(rec[mean_key])
    rec[mean_key] = float(rec[mean_key]) + delta / float(n)
    delta2 = float(value) - float(rec[mean_key])
    rec[m2_key] = float(rec[m2_key]) + delta * delta2


def _mean_sd_from_rec(rec: dict, key: str) -> Tuple[float, float]:
    n = int(rec.get("n_iters", 0))
    mean = float(rec.get(f"{key}_mean", float("nan")))
    if n <= 0:
        return float("nan"), float("nan")
    if n == 1:
        return mean, 0.0
    m2 = float(rec.get(f"{key}_M2", 0.0))
    return mean, float(math.sqrt(max(0.0, m2 / float(n))))


def _majority_external_outcome(rec: Optional[dict] = None) -> str:
    """Majority vote with deterministic probability-based tie-breaks.

    When multiple labels have the same vote count, break ties by the corresponding mean predicted
    probability accumulated across MC iterations for that external (SMILES, Protocol) pair.
    """
    if rec is None:
        return "unknown"
    c = Counter(rec.get("pred_outcome_counts", {}))
    if not c:
        return "unknown"
    best = max(c.values())
    candidates = [k for k, v in c.items() if v == best]
    if len(candidates) == 1:
        return sorted(candidates)[0]

    def _mean_prob_for_label(label: str) -> float:
        if label == "agonist":
            return float(rec.get("p_ag_mean", float("-inf")))
        elif label == "antagonist":
            return float(rec.get("p_ant_mean", float("-inf")))
        elif label == "inactive":
            branch = int(rec.get("branch", -1))
            if branch == 1:
                return float(rec.get("p_mi_mean", float("-inf")))
            if branch == 0:
                return float(rec.get("p_nm_inactive_mean", float("-inf")))
            return float("-inf")
        elif label == "active":
            return float(rec.get("p_nm_active_mean", float("-inf")))
        return float("-inf")

    # In the rare case that both vote counts and mean probabilities tie exactly, the final deterministic
    # fallback is alphabetical because ``sorted(candidates)`` fixes the order before ``max``.
    return max(sorted(candidates), key=_mean_prob_for_label)


def _fmt_mean_pm_sd_from_rec(rec: dict, key: str) -> str:
    m, s = _mean_sd_from_rec(rec, key)
    if not (math.isfinite(m) and math.isfinite(s)):
        return "nan(±nan)"
    return f"{m:.4f}(±{s:.4f})"


def _batch_dict_from_protocol_text_names(
    protocol_names: List[str],
    protocol_text_lookup: Dict[str, Dict[str, torch.Tensor]],
) -> dict:
    """Build a minimal collate-style batch with padded ``text_tokens`` for external inference."""
    text_dim = int(next(iter(protocol_text_lookup.values()))["tokens"].size(-1))
    max_l = max(int(protocol_text_lookup[p]["tokens"].size(0)) for p in protocol_names)
    B = len(protocol_names)
    T_tokens = torch.zeros(B, max_l, text_dim, dtype=torch.float32)
    text_valid_mask = torch.zeros(B, max_l, dtype=torch.bool)
    for i, pname in enumerate(protocol_names):
        ent = protocol_text_lookup[pname]
        t = ent["tokens"]
        m = ent["mask"]
        L = int(t.size(0))
        T_tokens[i, :L] = t
        text_valid_mask[i, :L] = m.bool() if m.dtype != torch.bool else m
    return {"text_tokens": T_tokens, "text_valid_mask": text_valid_mask}


# ER agonist protocols used for consensus external shortlists (luc-p2, luc-p4, bla-p2).
EXTERNAL_ER_AGONIST_PROTOCOLS = (
    "tox21-er-luc-bg1-4e2-agonist-p2",
    "tox21-er-luc-bg1-4e2-agonist-p4",
    "tox21-er-bla-agonist-p2",
)


def resolve_external_protocol_allowlist(
    all_protocol_names: List[str],
    cfg,
) -> List[str]:
    """Restrict protocols used for external inference only (training stays full-panel).

    ``EXTERNAL_PROTOCOL_ALLOWLIST``:
      - None / \"\" / \"all\" / \"none\" / \"off\" → all protocols
      - \"er_agonist_viability\" → 3 ER agonist protocols + any name containing \"viability\"
      - comma-separated Protocol_name list (must exist in ``all_protocol_names``)
      - list/tuple of Protocol_name strings
    """
    raw = getattr(cfg, "EXTERNAL_PROTOCOL_ALLOWLIST", None)
    available = [str(p) for p in all_protocol_names]
    avail_set = set(available)

    if raw is None:
        return list(available)
    if isinstance(raw, (list, tuple, set)):
        requested = [str(x).strip() for x in raw if str(x).strip()]
    else:
        text = str(raw).strip().strip('"').strip("'")
        if not text or text.lower() in ("none", "all", "off", "full"):
            return list(available)
        if text.lower() in ("er_agonist_viability", "er+viability", "er_viability"):
            er = [p for p in EXTERNAL_ER_AGONIST_PROTOCOLS if p in avail_set]
            missing_er = [p for p in EXTERNAL_ER_AGONIST_PROTOCOLS if p not in avail_set]
            if missing_er:
                logging.warning(
                    "EXTERNAL_PROTOCOL_ALLOWLIST preset er_agonist_viability: missing ER protocols in teacher set: %s",
                    missing_er,
                )
            viab = sorted(p for p in available if "viability" in p.lower())
            selected = list(dict.fromkeys([*er, *viab]))
            if not selected:
                raise ValueError(
                    "EXTERNAL_PROTOCOL_ALLOWLIST=er_agonist_viability matched no protocols in the teacher CLS table."
                )
            logging.info(
                "EXTERNAL_PROTOCOL_ALLOWLIST=er_agonist_viability → %d protocols "
                "(%d ER agonist, %d viability) for external inference only",
                len(selected),
                len(er),
                len(viab),
            )
            for p in selected:
                logging.info("  external protocol: %s", p)
            return selected
        requested = [x.strip() for x in text.split(",") if x.strip()]

    if not requested:
        return list(available)

    missing = [p for p in requested if p not in avail_set]
    if missing:
        raise ValueError(
            "EXTERNAL_PROTOCOL_ALLOWLIST names not in teacher Protocol_name set: "
            + ", ".join(missing)
        )
    # Preserve allowlist order; drop dupes.
    selected = list(dict.fromkeys(requested))
    logging.info(
        "EXTERNAL_PROTOCOL_ALLOWLIST → %d / %d protocols for external inference only",
        len(selected),
        len(available),
    )
    for p in selected:
        logging.info("  external protocol: %s", p)
    return selected


def _protocol_branch_flags(full_pool_df: pd.DataFrame, protocol_names: List[str]) -> Dict[str, int]:
    """Map Protocol_name → branch_is_mech (1 / 0 / -1) from labeled pool rows."""
    d = full_pool_df if "branch_is_mech" in full_pool_df.columns else add_branch_labels(full_pool_df.copy())
    out: Dict[str, int] = {}
    for proto in protocol_names:
        sub = d.loc[d["Protocol_name"].astype(str).str.strip() == str(proto).strip()]
        if sub.empty:
            out[str(proto)] = -1
            continue
        br = pd.to_numeric(sub["branch_is_mech"], errors="coerce").fillna(-1).astype(int)
        vals = sorted({int(x) for x in br.unique().tolist() if int(x) in (0, 1)})
        if len(vals) == 1:
            out[str(proto)] = vals[0]
        elif not vals:
            out[str(proto)] = -1
        else:
            logging.warning(
                "Protocol %r has mixed branch_is_mech=%s; treating as unknown for loss scope.",
                proto,
                sorted(set(int(x) for x in br.unique().tolist())),
            )
            out[str(proto)] = -1
    return out


def resolve_branch_train_loss_scope_from_protocols(
    full_pool_df: pd.DataFrame,
    selected_protocols: List[str],
    all_protocol_names: List[str],
) -> str:
    """``both`` | ``mech`` | ``nonmech`` from a resolved external (or single) protocol list."""
    selected = [str(p).strip() for p in selected_protocols if str(p).strip()]
    available = [str(p) for p in all_protocol_names]
    if not selected:
        return "both"
    if len(selected) >= len(available) and set(selected) == set(available):
        return "both"
    flags = _protocol_branch_flags(full_pool_df, selected)
    vals = [flags[p] for p in selected]
    if any(v < 0 for v in vals):
        logging.warning(
            "External/single protocol list has protocol(s) with unknown Mode/branch; "
            "keeping both mech and non-mech Phase 2 losses."
        )
        return "both"
    uniq = set(vals)
    if uniq == {1}:
        return "mech"
    if uniq == {0}:
        return "nonmech"
    logging.info(
        "External/single protocol list mixes mechanism and non-mechanism Modes → "
        "keeping both branch losses (selected=%s).",
        selected,
    )
    return "both"


def resolve_branch_train_loss_scope_from_external_protocol(
    full_pool_df: pd.DataFrame,
    all_protocol_names: List[str],
    cfg,
) -> str:
    """``both`` | ``mech`` | ``nonmech`` from ``EXTERNAL_PROTOCOL_ALLOWLIST`` / ``--external-protocol``."""
    selected = resolve_external_protocol_allowlist(all_protocol_names, cfg)
    return resolve_branch_train_loss_scope_from_protocols(full_pool_df, selected, all_protocol_names)


def apply_branch_train_loss_scope(
    full_pool_df: pd.DataFrame,
    selected_protocols: List[str],
    all_protocol_names: List[str],
    cfg,
) -> str:
    """Set ``cfg.BRANCH_TRAIN_LOSS_BRANCHES`` from the protocols used for external scoring.

    Mechanism-only external list → mech CE only; non-mech-only → non-mech CE only; else both.
    Pan **training pool** is unchanged (per-branch balance still keeps both Modes when present).
    """
    scope = resolve_branch_train_loss_scope_from_protocols(
        full_pool_df, selected_protocols, all_protocol_names
    )
    cfg.BRANCH_TRAIN_LOSS_BRANCHES = scope
    if scope == "both":
        logging.info(
            "BRANCH_TRAIN_LOSS_BRANCHES=both (mech + non-mech CE); "
            "external/single protocol set is full-panel or mixed Mode."
        )
        return scope

    logging.info(
        "BRANCH_TRAIN_LOSS_BRANCHES=%s — Phase 2 / live-teacher CE use %s loss only "
        "(from --external-protocol / external protocol list; pan train pool unchanged).",
        scope,
        "mechanism" if scope == "mech" else "non-mechanism",
    )
    raw_es = getattr(cfg, "BRANCH_PHASE2_EARLY_STOP_METRIC", None)
    es = None if raw_es is None else str(raw_es).strip().lower()
    if scope == "mech":
        if es in (None, "", "auto", "nonmech2_f1", "nonmech_f1"):
            cfg.BRANCH_PHASE2_EARLY_STOP_METRIC = "mech_ag_ant_f1"
            logging.info(
                "BRANCH_PHASE2_EARLY_STOP_METRIC → mech_ag_ant_f1 (mech-specialized from external protocol)."
            )
    else:
        if es in (None, "", "auto", "mech_ag_ant_f1", "macro_f1"):
            cfg.BRANCH_PHASE2_EARLY_STOP_METRIC = "nonmech2_f1"
            logging.info(
                "BRANCH_PHASE2_EARLY_STOP_METRIC → nonmech2_f1 (non-mech-specialized from external protocol)."
            )
    return scope


def apply_branch_train_loss_scope_from_external_protocol(
    full_pool_df: pd.DataFrame,
    all_protocol_names: List[str],
    cfg,
) -> str:
    """Compatibility wrapper: resolve EXTERNAL allowlist then :func:`apply_branch_train_loss_scope`."""
    selected = resolve_external_protocol_allowlist(all_protocol_names, cfg)
    return apply_branch_train_loss_scope(full_pool_df, selected, all_protocol_names, cfg)


def _mc_balance_kwargs_from_cfg(cfg) -> dict:
    """Kwargs for ``mc.mc_balanced_pool_then_split_smiles`` from branch ProtocolConfig.

    Per-protocol balance always uses ``branch_scope='both'`` so a pan train pool stays pan even when
    ``BRANCH_TRAIN_LOSS_BRANCHES`` is mech/nonmech (loss masking is separate). Single-protocol pools
    naturally have only one protocol present.
    """
    per_protocol = getattr(cfg, "BRANCH_PER_PROTOCOL_BALANCE", None)
    if per_protocol is None:
        per_protocol = getattr(cfg, "BRANCH_PER_BRANCH_BALANCE", True)
    return {
        "active_sample_frac": float(getattr(cfg, "MC_ACTIVE_SAMPLE_FRAC", 1.0)),
        "train_frac": float(getattr(cfg, "MC_SPLIT_TRAIN_FRAC", 0.7)),
        "val_frac": float(getattr(cfg, "MC_SPLIT_VAL_FRAC", 0.15)),
        "per_protocol": bool(per_protocol),
        "branch_scope": "both",
    }


def resolve_branch_single_protocol(
    all_protocol_names: List[str],
    cfg,
    *,
    allow_missing: bool = False,
) -> Optional[str]:
    """Return a validated single Protocol_name for BRANCH_SINGLE_PROTOCOL / --protocol, or None.

    ``allow_missing=True``: skip the teacher-vocab check (used when a custom-pool overlay
    will register a new pseudo-protocol name that is not yet in ``assay_cls_agg_full.pkl``).
    """
    raw = getattr(cfg, "BRANCH_SINGLE_PROTOCOL", None)
    if raw is None:
        return None
    name = str(raw).strip().strip('"').strip("'")
    if not name or name.lower() in ("none", "all", "off", "full"):
        return None
    available = {str(p) for p in all_protocol_names}
    if name not in available and not allow_missing:
        sample = ", ".join(sorted(available)[:8])
        raise ValueError(
            f"BRANCH_SINGLE_PROTOCOL / --protocol {name!r} is not in the teacher Protocol_name set "
            f"(n={len(available)}). Examples: {sample}, ..."
        )
    return name


def rebuild_protocol_vocab_from_teacher(teacher_cls_df: pd.DataFrame) -> Tuple[List[str], Dict[str, int]]:
    """Rebuild sorted protocol list + index map (call after teacher overlay injects a pseudo-protocol)."""
    protocol_names = sorted(str(p) for p in teacher_cls_df["Protocol_name"].astype(str).unique())
    protocol_to_idx = {name: i for i, name in enumerate(protocol_names)}
    return protocol_names, protocol_to_idx


def filter_pool_to_single_protocol(full_pool_df: pd.DataFrame, protocol_name: str) -> pd.DataFrame:
    """Keep only rows for ``protocol_name`` (MC train/val/test pool)."""
    col = full_pool_df["Protocol_name"].astype(str)
    out = full_pool_df.loc[col == str(protocol_name)].copy()
    if out.empty:
        raise ValueError(
            f"No rows in MC pool for protocol {protocol_name!r} after CC2 aggregation / labeling."
        )
    n_smi = out["SMILES"].astype(str).str.strip().nunique()
    a = pd.to_numeric(out.get("activity_label_cc2"), errors="coerce")
    n_act = int((a == 1).sum()) if a is not None else -1
    n_inact = int((a == 0).sum()) if a is not None else -1
    logging.info(
        "BRANCH_SINGLE_PROTOCOL=%s → MC pool rows=%s unique_SMILES=%s "
        "CC2_active=%s CC2_inactive=%s (full protocol embedding table unchanged)",
        protocol_name,
        f"{len(out):,}",
        f"{n_smi:,}",
        f"{n_act:,}" if n_act >= 0 else "n/a",
        f"{n_inact:,}" if n_inact >= 0 else "n/a",
    )
    return out.reset_index(drop=True)


def resolve_branch_custom_pool_path(cfg) -> Optional[Path]:
    """Return BRANCH_CUSTOM_POOL_PATH if set, else None."""
    raw = getattr(cfg, "BRANCH_CUSTOM_POOL_PATH", None)
    if raw is None:
        return None
    text = str(raw).strip().strip('"').strip("'")
    if not text or text.lower() in ("none", "off", "false", ""):
        return None
    return Path(text).expanduser().resolve()


def resolve_branch_custom_teacher_overlay_path(cfg) -> Optional[Path]:
    """Return BRANCH_CUSTOM_TEACHER_OVERLAY_PATH if set, else None."""
    raw = getattr(cfg, "BRANCH_CUSTOM_TEACHER_OVERLAY_PATH", None)
    if raw is None:
        return None
    text = str(raw).strip().strip('"').strip("'")
    if not text or text.lower() in ("none", "off", "false", ""):
        return None
    return Path(text).expanduser().resolve()


def resolve_branch_union_protocols(cfg) -> Optional[List[str]]:
    """Return source protocols for an in-memory union pool, or None."""
    raw = getattr(cfg, "BRANCH_UNION_PROTOCOLS", None)
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        parts = [str(x).strip() for x in raw]
    else:
        text = str(raw).strip().strip('"').strip("'")
        if not text or text.lower() in ("none", "off", "false", ""):
            return None
        parts = [p.strip() for p in text.split(",")]
    out = [p for p in parts if p]
    return out or None


def apply_teacher_cls_overlay_df(
    teacher_cls_df: pd.DataFrame,
    overlay: pd.DataFrame,
    *,
    source_label: str = "in-memory overlay",
) -> pd.DataFrame:
    """Replace/insert teacher rows for keys present in an overlay DataFrame."""
    if not isinstance(overlay, pd.DataFrame):
        raise TypeError(f"Teacher overlay must be a DataFrame; got {type(overlay)}")
    need = {"SMILES", "Protocol_name", "CLS"}
    missing = sorted(need - set(overlay.columns))
    if missing:
        raise ValueError(f"Teacher overlay missing columns: {missing}")

    base = teacher_cls_df.copy()
    ov = overlay.copy()
    base["_k_smi"] = base["SMILES"].astype(str).str.strip()
    base["_k_proto"] = base["Protocol_name"].astype(str)
    ov["_k_smi"] = ov["SMILES"].astype(str).str.strip()
    ov["_k_proto"] = ov["Protocol_name"].astype(str)
    keys = set(zip(ov["_k_smi"], ov["_k_proto"]))
    before = len(base)
    keep = ~pd.Series(list(zip(base["_k_smi"], base["_k_proto"])), index=base.index).isin(keys)
    base = base.loc[keep].drop(columns=["_k_smi", "_k_proto"])
    ov = ov.drop(columns=["_k_smi", "_k_proto"])
    for c in base.columns:
        if c not in ov.columns:
            ov[c] = np.nan
    cols = list(dict.fromkeys([*base.columns.tolist(), *ov.columns.tolist()]))
    merged = pd.concat([base.reindex(columns=cols), ov.reindex(columns=cols)], ignore_index=True)
    logging.info(
        "Teacher CLS overlay (%s) → replaced/inserted %s keys (teacher rows %s → %s)",
        source_label,
        f"{len(keys):,}",
        f"{before:,}",
        f"{len(merged):,}",
    )
    return merged


def load_custom_branch_pool(path: Path) -> pd.DataFrame:
    """Load a prebuilt branch-labeled MC pool pickle (DataFrame)."""
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"BRANCH_CUSTOM_POOL_PATH not found: {path}")
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict) and "pool" in obj:
        df = obj["pool"]
    else:
        df = obj
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Custom pool must be a DataFrame (or dict with 'pool'); got {type(df)}")
    required = {"SMILES", "Protocol_name", "activity_label_cc2", "mech3_label", "branch_is_mech"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Custom pool missing required columns: {missing}")
    out = df.copy().reset_index(drop=True)
    if not _has_branch_labels(out):
        out = add_branch_labels(out)
    n_smi = out["SMILES"].astype(str).str.strip().nunique()
    a = pd.to_numeric(out["activity_label_cc2"], errors="coerce")
    logging.info(
        "BRANCH_CUSTOM_POOL_PATH=%s → rows=%s unique_SMILES=%s "
        "CC2_active=%s CC2_inactive=%s protocols=%s",
        path,
        f"{len(out):,}",
        f"{n_smi:,}",
        f"{int((a == 1).sum()):,}",
        f"{int((a == 0).sum()):,}",
        sorted(out["Protocol_name"].astype(str).unique().tolist()),
    )
    return out


def apply_teacher_cls_overlay(teacher_cls_df: pd.DataFrame, overlay_path: Path) -> pd.DataFrame:
    """Replace/insert teacher rows for keys present in the overlay pickle."""
    overlay_path = Path(overlay_path).expanduser().resolve()
    if not overlay_path.is_file():
        raise FileNotFoundError(f"BRANCH_CUSTOM_TEACHER_OVERLAY_PATH not found: {overlay_path}")
    with open(overlay_path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict) and "teacher_overlay" in obj:
        overlay = obj["teacher_overlay"]
    else:
        overlay = obj
    return apply_teacher_cls_overlay_df(
        teacher_cls_df, overlay, source_label=str(overlay_path)
    )


def assert_custom_pool_teacher_coverage(
    pool_df: pd.DataFrame,
    teacher_cls_df: pd.DataFrame,
) -> None:
    """Fail fast if any custom-pool (SMILES, Protocol_name) lacks CLS (+ dr_tokens when required)."""

    def _missing_cell(x) -> bool:
        if x is None:
            return True
        if isinstance(x, float) and np.isnan(x):
            return True
        # numpy / list embeddings are present; pd.isna on arrays is ambiguous.
        if isinstance(x, (np.ndarray, list, tuple)):
            return len(x) == 0
        try:
            return bool(pd.isna(x))
        except (ValueError, TypeError):
            return False

    t = teacher_cls_df.copy()
    t["_k_smi"] = t["SMILES"].astype(str).str.strip()
    t["_k_proto"] = t["Protocol_name"].astype(str)
    keyed = t.drop_duplicates(subset=["_k_smi", "_k_proto"], keep="first").set_index(
        ["_k_smi", "_k_proto"], drop=False
    )
    missing: List[Tuple[str, str]] = []
    missing_dr: List[Tuple[str, str]] = []
    require_dr = "dr_tokens" in teacher_cls_df.columns
    for smi, proto in zip(
        pool_df["SMILES"].astype(str).str.strip(),
        pool_df["Protocol_name"].astype(str),
    ):
        key = (smi, proto)
        if key not in keyed.index:
            missing.append(key)
            continue
        row = keyed.loc[key]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        if _missing_cell(row.get("CLS")):
            missing.append(key)
            continue
        if require_dr and _missing_cell(row.get("dr_tokens")):
            missing_dr.append(key)
    if missing:
        sample = ", ".join(f"({s[:32]}…, {p})" for s, p in missing[:5])
        raise ValueError(
            f"Custom pool has {len(missing):,} (SMILES, Protocol_name) keys without teacher CLS "
            f"after overlay (Dataset would silently drop them). Examples: {sample}"
        )
    if missing_dr:
        sample = ", ".join(f"({s[:32]}…, {p})" for s, p in missing_dr[:5])
        raise ValueError(
            f"Custom pool has {len(missing_dr):,} keys without dr_tokens after overlay. "
            f"Examples: {sample}"
        )


def inject_custom_pool_text_teacher_cache(pool_df: pd.DataFrame) -> int:
    """Map BioLink text-teacher cache onto the pseudo-protocol using ``emb_protocols``.

    Stock text caches are keyed by real assay names. Without this, Phase-1 BioLink distill
    returns None for every custom-pool batch (silent no-op).
    """
    cache = getattr(ProtocolConfig, "TEXT_TEACHER_EMBEDDING_CACHE", None)
    if cache is None or len(cache) == 0:
        return 0
    if "emb_protocols" not in pool_df.columns:
        logging.warning(
            "Custom pool has no emb_protocols column — cannot inject BioLink text-teacher keys "
            "for the pseudo-protocol (text distill may no-op)."
        )
        return 0
    n_new = 0
    n_miss = 0
    for _, row in pool_df.iterrows():
        smi = str(row["SMILES"]).strip()
        host = str(row["Protocol_name"])
        dest = (smi, host)
        if dest in cache:
            continue
        srcs = [p.strip() for p in str(row.get("emb_protocols", "")).split(",") if p.strip()]
        embs = []
        for p in srcs:
            e = cache.get((smi, p))
            if e is not None:
                embs.append(e)
        if not embs:
            n_miss += 1
            continue
        if len(embs) == 1:
            cache[dest] = embs[0]
        else:
            cache[dest] = torch.stack([e.detach().float() for e in embs], dim=0).mean(dim=0)
        n_new += 1
    logging.info(
        "Custom-pool BioLink text-teacher inject: added=%s already_present_or_skipped=%s "
        "no_source_embedding=%s (cache size now %s)",
        f"{n_new:,}",
        f"{len(pool_df) - n_new - n_miss:,}",
        f"{n_miss:,}",
        f"{len(cache):,}",
    )
    return n_new


def predict_external_branch_one_iter(
    model,
    external_df: pd.DataFrame,
    protocol_names: List[str],
    protocol_to_idx: Dict[str, int],
    protocol_branch_map: Dict[str, int],
    protocol_assay_meta: Optional[Dict[str, torch.Tensor]],
    cfg,
    activity_threshold: Optional[float],
    h_chem_cache=None,
    accum=None,
    toxprint_by_smiles: Optional[Dict[str, np.ndarray]] = None,
    toxprint_dim: int = 729,
    toxprint_key_col: str = "SMILES",
    protocol_text_lookup: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
    protocol_mode_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Dict[str, float]]:
    """Accumulate one MC iteration of external predictions into running stats keyed by (SMILES, Protocol_name).

    Returns per-branch maps of ``DTXSID|PROTOCOL_NAME`` → P(active) for this iteration
    (mechanism: Pag+Pant; non-mechanism: P_active). Used for labeled external metrics when
    ``EXTERNAL_LABELS_DIR`` is set.
    """
    device = cfg.DEVICE
    batch_size = int(getattr(cfg, "EXTERNAL_BATCH_SIZE", getattr(cfg, "BATCH_SIZE", 512)))
    chunk_size = int(getattr(cfg, "EXTERNAL_CHUNK_SIZE", 5000))
    n_chem = len(external_df)
    smi_list = external_df["SMILES"].astype(str).str.strip().tolist()
    dtx = external_df["DTXSID"].astype(str).values
    pnm = external_df["PREFERRED_NAME"].astype(str).values
    if "MAX_MORGAN_SIMILARITY_TO_TOX21" in external_df.columns:
        sim_arr = pd.to_numeric(external_df["MAX_MORGAN_SIMILARITY_TO_TOX21"], errors="coerce").to_numpy(
            dtype=np.float64
        )
    else:
        sim_arr = np.full(n_chem, np.nan, dtype=np.float64)
    if accum is None:
        raise ValueError("predict_external_branch_one_iter requires an accum mapping for running statistics.")
    protocol_mode_map = protocol_mode_map or {}
    iter_scores: Dict[str, Dict[str, float]] = {"mechanism": {}, "nonmechanism": {}}
    # Materialize ToxPrint / Morgan **once per chemical** (not per protocol). Prefer the
    # process-level prefetch cache so MC iters do not rebuild the [N_chem, D] matrix.
    sm = str(getattr(model, "structure_mode", "chemberta"))
    need_tp = structure_mode_needs_toxprint(sm)
    need_mg = structure_mode_needs_morgan(sm)
    fp_resolver = _ACTIVE_BRANCH_FP_RESOLVER
    chem_tox: Optional[np.ndarray] = None  # [N_chem, D]
    chem_morgan: Optional[np.ndarray] = None
    # Reuse process prefetch when N matches (external chemical list is fixed across MC iters).
    cached = _EXTERNAL_FP_CACHE.get("toxprint")
    if need_tp and isinstance(cached, np.ndarray) and cached.shape[0] == n_chem:
        chem_tox = cached
    cached_m = _EXTERNAL_FP_CACHE.get("morgan")
    if need_mg and isinstance(cached_m, np.ndarray) and cached_m.shape[0] == n_chem:
        chem_morgan = cached_m
    if need_tp and chem_tox is None:
        if fp_resolver is not None:
            chem_tox = fp_resolver.batch_toxprint(smi_list)
        elif toxprint_by_smiles is not None:
            if (toxprint_key_col or "SMILES").lower() == "smiles":
                keys = smi_list
            else:
                kc = toxprint_key_col
                if kc not in external_df.columns:
                    raise KeyError(
                        f"External prediction needs BRANCH_TOXPRINT_KEY_COLUMN={kc!r} on external_df; "
                        f"columns={list(external_df.columns)}"
                    )
                keys = []
                for raw in external_df[kc].tolist():
                    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                        keys.append("")
                    else:
                        keys.append(str(raw).strip())
            chem_tox = np.zeros((n_chem, int(toxprint_dim)), dtype=np.float32)
            for i, k in enumerate(keys):
                v = toxprint_by_smiles.get(k) if k else None
                if v is not None:
                    a = np.asarray(v, dtype=np.float32).ravel()
                    n = min(int(a.size), int(toxprint_dim))
                    if n > 0:
                        chem_tox[i, :n] = a[:n]
        if chem_tox is not None:
            _EXTERNAL_FP_CACHE["toxprint"] = chem_tox
            _EXTERNAL_FP_CACHE["n"] = n_chem
    if need_mg and chem_morgan is None:
        if fp_resolver is not None:
            chem_morgan = fp_resolver.batch_morgan(smi_list)
            _EXTERNAL_FP_CACHE["morgan"] = chem_morgan
            _EXTERNAL_FP_CACHE["n"] = n_chem
    model.eval()
    with torch.no_grad():
        for chunk_start in range(0, n_chem, chunk_size):
            chunk_end = min(chunk_start + chunk_size, n_chem)
            pairs_smiles: List[str] = []
            pairs_proto: List[int] = []
            pairs_pname: List[str] = []
            pairs_chem_idx: List[int] = []

            for local_i in range(chunk_start, chunk_end):
                smi = smi_list[local_i]
                for pname in protocol_names:
                    pairs_smiles.append(smi)
                    pairs_proto.append(protocol_to_idx[pname])
                    pairs_pname.append(pname)
                    pairs_chem_idx.append(local_i)

            for start in range(0, len(pairs_smiles), batch_size):
                end = min(start + batch_size, len(pairs_smiles))
                smi_b = pairs_smiles[start:end]
                proto_b = torch.tensor(pairs_proto[start:end], dtype=torch.long, device=device)
                assay_b = None
                if protocol_assay_meta is not None:
                    assay_b = torch.cat([protocol_assay_meta[p] for p in pairs_pname[start:end]], dim=0).to(device)
                chem_idx_slice = pairs_chem_idx[start:end]
                idx_np = np.asarray(chem_idx_slice, dtype=np.int64)
                ext_batch: dict = {}
                tox_vec = None
                morg_vec = None
                if chem_tox is not None:
                    tox_vec = torch.from_numpy(chem_tox[idx_np]).to(device=device, dtype=torch.float32)
                    ext_batch["toxprint"] = tox_vec
                if chem_morgan is not None:
                    morg_vec = torch.from_numpy(chem_morgan[idx_np]).to(device=device, dtype=torch.float32)
                    ext_batch["morgan"] = morg_vec
                if protocol_text_lookup is not None:
                    ext_batch.update(
                        _batch_dict_from_protocol_text_names(
                            pairs_pname[start:end], protocol_text_lookup
                        )
                    )
                autocast_ctx = get_autocast() if cfg.USE_AMP else get_autocast_disabled()
                with autocast_ctx:
                    if protocol_text_lookup is not None or ext_batch:
                        mech_logits, nonmech_logits, _, _, _, _ = branch_forward(
                            model, smi_b, proto_b, ext_batch, device, h_chem_cache=h_chem_cache
                        )
                    else:
                        mech_logits, nonmech_logits, _, _, _, _ = model(
                            smi_b,
                            proto_b,
                            h_chem_cache=h_chem_cache,
                            assay_meta_idxs=assay_b,
                            toxprint_vec=tox_vec,
                            morgan_vec=morg_vec,
                        )
                p_mech = torch.softmax(mech_logits.float(), dim=1).cpu().numpy()
                p_nonmech = torch.softmax(nonmech_logits.float(), dim=1).cpu().numpy()
                mech_pred = mech_logits.argmax(dim=1).cpu().numpy().astype(np.int64)
                nonmech_pred = nonmech_logits.argmax(dim=1).cpu().numpy().astype(np.int64)

                for j in range(end - start):
                    # ``pairs_chem_idx`` stores indices into the full ``external_df`` / ``dtx`` / ``pnm`` arrays,
                    # not the current chunk-local offset, so these lookups intentionally use the global row index.
                    chem_i = pairs_chem_idx[start + j]
                    pname = pairs_pname[start + j]
                    br = int(protocol_branch_map.get(pname, -1))
                    pm = p_mech[j]
                    pn = p_nonmech[j]
                    mp = int(mech_pred[j])
                    nonmech_pred_i = int(nonmech_pred[j])
                    if br == 1:
                        p_active = float(pm[0] + pm[1])
                    elif br == 0:
                        p_active = float(pn[NONMECH_CLASS_ACTIVE])
                    else:
                        p_active = 0.5

                    mode = str(protocol_mode_map.get(pname, "") or "")
                    pred_str = _external_pred_outcome_string(
                        br, p_active, mp, nonmech_pred_i, activity_threshold, protocol_mode=mode
                    )
                    k = (smi_list[chem_i].strip(), pname)
                    rec = accum[k]
                    if rec["dtxsid"] is None:
                        rec["dtxsid"] = dtx[chem_i]
                        rec["preferred_name"] = pnm[chem_i]
                        rec["smiles"] = smi_list[chem_i]
                        rec["protocol_name"] = pname
                        rec["branch"] = br
                        rec["protocol_mode"] = mode
                        rec["max_similarity_to_tox21"] = float(sim_arr[chem_i])
                    rec["n_iters"] = int(rec.get("n_iters", 0)) + 1  # must be incremented BEFORE _welford_update calls
                    rec["pred_outcome_counts"][pred_str] += 1
                    _welford_update(rec, "p_ag", float(pm[0]))
                    _welford_update(rec, "p_ant", float(pm[1]))
                    _welford_update(rec, "p_mi", float(pm[2]))
                    _welford_update(rec, "p_nm_active", float(pn[NONMECH_CLASS_ACTIVE]))
                    _welford_update(rec, "p_nm_inactive", float(pn[NONMECH_CLASS_INACTIVE]))
                    label_key = f"{dtx[chem_i]}|{pname}"
                    if br == 1:
                        iter_scores["mechanism"][label_key] = p_active
                    elif br == 0:
                        iter_scores["nonmechanism"][label_key] = p_active
    return iter_scores


def write_external_branch_mc_ensemble_csvs(
    accum,
    protocol_branch_map: Dict[str, int],
    result_dir: Path,
    n_mc_iterations: int,
    n_external_chemicals: int,
) -> None:
    """Split by mechanism vs non-mechanism protocol Mode; write tab-delimited external prediction tables."""
    result_dir = Path(result_dir)
    if not accum:
        logging.warning("External accum empty; skip external branch TSV exports.")
        return

    rows_mech = []
    rows_non = []
    for (_smi, _proto), rec in sorted(accum.items(), key=lambda x: (x[0][1], x[0][0])):
        br = int(rec.get("branch", -1))
        pred_majority = _majority_external_outcome(rec=rec)
        sim = rec.get("max_similarity_to_tox21", float("nan"))
        try:
            sim_f = float(sim)
        except (TypeError, ValueError):
            sim_f = float("nan")
        base = {
            "DTXSID": rec.get("dtxsid", ""),
            "PREFERRED_NAME": rec.get("preferred_name", ""),
            "SMILES": rec.get("smiles", ""),
            "PROTOCOL_NAME": rec.get("protocol_name", ""),
            "PREDICTED_OUTCOME": pred_majority,
            "MAX_MORGAN_SIMILARITY_TO_TOX21": ("" if not math.isfinite(sim_f) else f"{sim_f:.4f}"),
            "n_mc_contributions": int(rec.get("n_iters", 0)),
            "n_mc_iterations_config": int(n_mc_iterations),
        }
        if br == 1:
            base["PROB_AGONIST(+/-sd)"] = _fmt_mean_pm_sd_from_rec(rec, "p_ag")
            base["PROB_ANTAGONIST(+/-sd)"] = _fmt_mean_pm_sd_from_rec(rec, "p_ant")
            base["PROB_INACTIVE(+/-sd)"] = _fmt_mean_pm_sd_from_rec(rec, "p_mi")
            rows_mech.append(base)
        elif br == 0:
            base["PROB_ACTIVE(+/-sd)"] = _fmt_mean_pm_sd_from_rec(rec, "p_nm_active")
            base["PROB_INACTIVE(+/-sd)"] = _fmt_mean_pm_sd_from_rec(rec, "p_nm_inactive")
            rows_non.append(base)

    if rows_mech:
        p_m = result_dir / "external_predictions_mechanism_branch_mc_ensemble.tsv"
        pd.DataFrame(rows_mech).to_csv(p_m, index=False, sep="\t")
        logging.info("Wrote mechanism-branch external predictions: %s (%s rows)", p_m, f"{len(rows_mech):,}")
    else:
        logging.warning("No mechanism-branch external rows (check protocol Mode map).")

    if rows_non:
        p_n = result_dir / "external_predictions_nonmechanism_branch_mc_ensemble.tsv"
        pd.DataFrame(rows_non).to_csv(p_n, index=False, sep="\t")
        logging.info("Wrote non-mechanism-branch external predictions: %s (%s rows)", p_n, f"{len(rows_non):,}")
    else:
        logging.warning("No non-mechanism-branch external rows (check protocol Mode map).")

    n_tot = int(n_external_chemicals) if n_external_chemicals > 0 else len({k[0] for k in accum.keys()})
    proto_active = defaultdict(int)
    for (_smi, proto), rec in accum.items():
        maj = _majority_external_outcome(rec=rec)
        br = int(rec.get("branch", -1))
        if (br == 1 and maj in ("agonist", "antagonist")) or (br == 0 and maj == "active"):
            proto_active[proto] += 1

    summary_rows = []
    for pname in sorted(protocol_branch_map.keys()):
        pred_active = int(proto_active.get(pname, 0))
        frac = float(pred_active) / float(n_tot) if n_tot > 0 else float("nan")
        summary_rows.append(
            {
                "PROTOCOL_NAME": pname,
                "CHEMICAL_COUNT": int(n_tot),
                "PREDICTED_ACTIVE_COUNT": int(pred_active),
                "FRACTION_ACTIVE": round(frac, 4) if math.isfinite(frac) else float("nan"),
            }
        )
    p_s = result_dir / "external_predictions_protocol_active_counts.tsv"
    pd.DataFrame(summary_rows).to_csv(p_s, index=False, sep="\t", float_format="%.4f")
    logging.info("Wrote external per-protocol active fractions: %s (%s protocols)", p_s, f"{len(summary_rows):,}")


EXTERNAL_LOPAC_METRIC_KEYS = (
    "auroc",
    "sensitivity",
    "specificity",
    "balanced_accuracy",
    "precision",
    "F1",
    "pred_active_rate",
    "N",
    "n_active",
    "n_inactive",
)


def _parse_external_eval_thresholds(cfg) -> List[float]:
    raw = getattr(cfg, "EXTERNAL_EVAL_THRESHOLDS", (0.5,))
    if raw is None:
        return [0.5]
    if isinstance(raw, (int, float)):
        return [float(raw)]
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.replace(";", ",").split(",") if p.strip()]
        out = [float(p) for p in parts]
        return out or [0.5]
    return [float(x) for x in raw]


def _external_label_key(dtxsid, protocol_name) -> str:
    return f"{str(dtxsid).strip()}|{str(protocol_name).strip()}"


def load_external_branch_labels(cfg) -> Optional[Dict[str, Dict[str, float]]]:
    """Load collapse_outcome binary labels keyed by ``DTXSID|PROTOCOL_NAME``.

    Returns ``{"mechanism": {...}, "nonmechanism": {...}}`` or None if unset/missing.
    """
    raw = getattr(cfg, "EXTERNAL_LABELS_DIR", None)
    if raw is None or str(raw).strip() in ("", "None", "none", "null"):
        return None
    label_dir = Path(str(raw)).expanduser().resolve()
    if not label_dir.is_dir():
        logging.warning("EXTERNAL_LABELS_DIR=%s is not a directory; skipping labeled external eval.", label_dir)
        return None
    out: Dict[str, Dict[str, float]] = {}
    for branch in ("mechanism", "nonmechanism"):
        path = label_dir / f"lopac_predictions_{branch}_branch_thresholded.xlsx"
        if not path.is_file():
            csv_path = label_dir / f"lopac_predictions_{branch}_branch_thresholded.csv"
            path = csv_path if csv_path.is_file() else path
        if not path.is_file():
            logging.warning("EXTERNAL_LABELS_DIR missing %s; skipping labeled external eval.", path.name)
            return None
        if path.suffix.lower() in (".xlsx", ".xls"):
            gt = pd.read_excel(path, usecols=["DTXSID", "PROTOCOL_NAME", "Assay Outcome"])
        else:
            gt = pd.read_csv(path, usecols=["DTXSID", "PROTOCOL_NAME", "Assay Outcome"])
        collapsed = gt["Assay Outcome"].map(mc.collapse_outcome)
        y = np.full(len(gt), np.nan, dtype=np.float64)
        y[collapsed.isin(["agonist", "antagonist"]).to_numpy()] = 1.0
        y[collapsed.eq("inactive").to_numpy()] = 0.0
        keys = [
            _external_label_key(d, p)
            for d, p in zip(gt["DTXSID"].astype(str), gt["PROTOCOL_NAME"].astype(str))
        ]
        mapping: Dict[str, float] = {}
        for k, yi in zip(keys, y):
            if not math.isfinite(float(yi)):
                continue
            mapping[k] = float(yi)
        out[branch] = mapping
        logging.info(
            "External labels [%s]: %s scored pairs (%s active) from %s",
            branch,
            f"{len(mapping):,}",
            f"{int(sum(1 for v in mapping.values() if v >= 0.5)):,}",
            path.name,
        )
    return out


def score_external_p_active_against_labels(
    scores_by_key: Dict[str, float],
    labels_by_key: Dict[str, float],
    threshold: float,
) -> dict:
    """Binary active metrics for one branch at a fixed P(active) threshold."""
    keys = [k for k in scores_by_key if k in labels_by_key]
    if not keys:
        return {
            "N": 0,
            "n_active": 0,
            "n_inactive": 0,
            "auroc": float("nan"),
            "sensitivity": float("nan"),
            "specificity": float("nan"),
            "precision": float("nan"),
            "F1": float("nan"),
            "balanced_accuracy": float("nan"),
            "pred_active_rate": float("nan"),
        }
    y = np.asarray([labels_by_key[k] for k in keys], dtype=np.float64)
    s = np.asarray([scores_by_key[k] for k in keys], dtype=np.float64)
    call = s >= float(threshold)
    tp = int(((y == 1) & call).sum())
    fn = int(((y == 1) & ~call).sum())
    tn = int(((y == 0) & ~call).sum())
    fp = int(((y == 0) & call).sum())
    sens = tp / (tp + fn) if tp + fn else float("nan")
    spec = tn / (tn + fp) if tn + fp else float("nan")
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = (
        2.0 * prec * sens / (prec + sens)
        if math.isfinite(prec) and math.isfinite(sens) and (prec + sens) > 0
        else float("nan")
    )
    n = tp + fn + tn + fp
    if len(np.unique(y)) < 2:
        auc = float("nan")
    else:
        auc = float(roc_auc_score(y, s))
    return {
        "N": n,
        "n_active": tp + fn,
        "n_inactive": tn + fp,
        "auroc": auc,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "F1": f1,
        "balanced_accuracy": 0.5 * (sens + spec) if math.isfinite(sens) and math.isfinite(spec) else float("nan"),
        "pred_active_rate": (tp + fp) / n if n else float("nan"),
    }


def external_accum_p_active_by_branch(accum) -> Dict[str, Dict[str, float]]:
    """MC-mean P(active) maps from the Welford external accumulator."""
    out: Dict[str, Dict[str, float]] = {"mechanism": {}, "nonmechanism": {}}
    if not accum:
        return out
    for (_smi, proto), rec in accum.items():
        dtx = rec.get("dtxsid")
        if dtx is None:
            continue
        br = int(rec.get("branch", -1))
        key = _external_label_key(dtx, rec.get("protocol_name", proto))
        if br == 1:
            out["mechanism"][key] = float(rec.get("p_ag_mean", 0.0)) + float(rec.get("p_ant_mean", 0.0))
        elif br == 0:
            out["nonmechanism"][key] = float(rec.get("p_nm_active_mean", 0.0))
    return out


def append_external_lopac_iter_metrics(
    rows: List[dict],
    *,
    mc_iter: int,
    iter_scores: Dict[str, Dict[str, float]],
    labels: Dict[str, Dict[str, float]],
    thresholds: List[float],
    source: str = "iteration",
) -> List[dict]:
    """Score one iteration (or ensemble) and append flat metric rows; return the new rows."""
    new_rows: List[dict] = []
    for branch in ("mechanism", "nonmechanism"):
        scores = iter_scores.get(branch) or {}
        lab = labels.get(branch) or {}
        for t in thresholds:
            rec = score_external_p_active_against_labels(scores, lab, t)
            row = {
                "source": source,
                "mc_iter": int(mc_iter) if source == "iteration" else "",
                "branch": branch,
                "threshold": float(t),
                **{k: rec[k] for k in EXTERNAL_LOPAC_METRIC_KEYS},
            }
            new_rows.append(row)
            rows.append(row)
    return new_rows


def write_external_lopac_metrics_tables(
    rows: List[dict],
    result_dir: Path,
    *,
    ensemble_rows: Optional[List[dict]] = None,
) -> None:
    """Write per-iteration (+ optional ensemble) labeled external metrics CSVs."""
    result_dir = Path(result_dir)
    if not rows and not ensemble_rows:
        return
    iter_rows = [r for r in rows if r.get("source") == "iteration"]
    if iter_rows:
        p = result_dir / "external_lopac_metrics_per_iteration.csv"
        pd.DataFrame(iter_rows).to_csv(p, index=False)
        logging.info("Wrote labeled external per-iteration metrics: %s (%s rows)", p, f"{len(iter_rows):,}")
    ens = list(ensemble_rows or [])
    if not ens:
        ens = [r for r in rows if r.get("source") == "ensemble"]
    if ens:
        p_e = result_dir / "external_lopac_ensemble_metrics.tsv"
        pd.DataFrame(ens).to_csv(p_e, index=False, sep="\t")
        logging.info("Wrote labeled external ensemble metrics: %s (%s rows)", p_e, f"{len(ens):,}")


def refresh_external_lopac_ensemble_metrics(
    mc_metrics: dict,
    accum,
    labels: Optional[Dict[str, Dict[str, float]]],
    thresholds: List[float],
) -> None:
    """Re-score MC-mean external probs so far; store under ``mc_metrics['external_lopac_ensemble']``."""
    if not labels or not accum:
        return
    ens_rows: List[dict] = []
    append_external_lopac_iter_metrics(
        ens_rows,
        mc_iter=-1,
        iter_scores=external_accum_p_active_by_branch(accum),
        labels=labels,
        thresholds=thresholds,
        source="ensemble",
    )
    mc_metrics["external_lopac_ensemble"] = ens_rows


MC_SUMMARY_CORE_KEYS = (
    "mech3_acc",
    "mech3_f1_macro",
    "nonmech2_acc",
    "nonmech2_f1",
    "activity_acc",
    "activity_f1_binary",
    "activity_auroc",
    "mech_branch_3class_acc",
    "mech_branch_3class_f1_macro",
    "nonmech_head_acc",
    "nonmech_head_f1_binary",
    "nonmech_branch_2class_f1_macro",
    "branch_activity_threshold",
)
MC_SUMMARY_ACTIVITY_CLASS_KEYS = (
    "activity_precision_inactive",
    "activity_recall_inactive",
    "activity_f1_inactive",
    "activity_precision_active",
    "activity_recall_active",
    "activity_f1_active",
)
# sklearn ``support``: true count per label (same order as P/R/F1 for that block).
MC_SUMMARY_ACTIVITY_SUPPORT_KEYS = (
    "activity_support_inactive",
    "activity_support_active",
)
MC_SUMMARY_MECH_CLASS_KEYS = (
    "mech_precision_agonist",
    "mech_recall_agonist",
    "mech_f1_agonist",
    "mech_precision_antagonist",
    "mech_recall_antagonist",
    "mech_f1_antagonist",
    "mech_precision_inactive",
    "mech_recall_inactive",
    "mech_f1_inactive",
)
MC_SUMMARY_MECH_SUPPORT_KEYS = (
    "mech_support_agonist",
    "mech_support_antagonist",
    "mech_support_inactive",
)
MC_SUMMARY_NONMECH_CLASS_KEYS = (
    "nonmech_precision_active",
    "nonmech_recall_active",
    "nonmech_f1_active",
    "nonmech_precision_inactive",
    "nonmech_recall_inactive",
    "nonmech_f1_inactive",
)
MC_SUMMARY_NONMECH_SUPPORT_KEYS = (
    "nonmech_support_active",
    "nonmech_support_inactive",
    "nonmech_head_support",
)
MC_SUMMARY_KEYS = (
    MC_SUMMARY_CORE_KEYS
    + MC_SUMMARY_ACTIVITY_CLASS_KEYS
    + MC_SUMMARY_ACTIVITY_SUPPORT_KEYS
    + MC_SUMMARY_MECH_CLASS_KEYS
    + MC_SUMMARY_MECH_SUPPORT_KEYS
    + MC_SUMMARY_NONMECH_CLASS_KEYS
    + MC_SUMMARY_NONMECH_SUPPORT_KEYS
)


def _metric_to_float(v):
    if v is None:
        return float("nan")
    if isinstance(v, (np.floating, np.integer)):
        v = float(v)
    if isinstance(v, float) and not math.isfinite(v):
        return float("nan")
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _m(x) -> str:
    return f"{float(x):.4f}" if isinstance(x, (int, float, np.floating)) and np.isfinite(x) else "nan"


def summarize_branch_mc_rows(rows):
    out = {}
    for k in MC_SUMMARY_KEYS:
        vals = []
        for r in rows:
            if not r:
                continue
            x = _metric_to_float(r.get(k, float("nan")))
            if math.isfinite(x):
                vals.append(x)
        if not vals:
            out[k] = {"mean": None, "std": None, "n": 0}
        elif len(vals) == 1:
            out[k] = {"mean": vals[0], "std": 0.0, "n": 1}
        else:
            a = np.array(vals, dtype=np.float64)
            out[k] = {"mean": float(a.mean()), "std": float(a.std(ddof=1)), "n": int(a.size)}
    return out


def per_protocol_binary_class_metrics(
    ev: BranchEvalResult,
    protocol_mode_map: Optional[Dict[str, str]] = None,
) -> Dict[str, dict]:
    """2-class P/R/F1 on one split, one entry per protocol.

    Mechanism protocols report the Mode class (agonist or antagonist) versus inactive.
    Non-mechanism protocols report active versus inactive. The off-mode mechanism class
    is not a reported label; a prediction of that class counts as incorrect.
    """
    protocol_mode_map = protocol_mode_map or {}
    if not ev.protocol_names:
        return {}
    proto = np.asarray([str(p).strip() for p in ev.protocol_names], dtype=object)
    br = np.asarray(ev.branch_is_mech).ravel()
    mt = np.asarray(ev.mech_true).ravel()
    mp = np.asarray(ev.mech_pred).ravel()
    nt = np.asarray(ev.nonmech_true).ravel()
    npred = np.asarray(ev.nonmech_pred).ravel()
    out: Dict[str, dict] = {}
    for pname in sorted(set(proto.tolist())):
        idx = np.flatnonzero(proto == pname)
        if idx.size == 0:
            continue
        is_mech = int((br[idx] == 1).sum()) >= int((br[idx] == 0).sum())
        if is_mech:
            mode = str(protocol_mode_map.get(pname, "") or "").strip().lower()
            if mode not in ("agonist", "antagonist"):
                if np.any(mt[idx] == 0):
                    mode = "agonist"
                elif np.any(mt[idx] == 1):
                    mode = "antagonist"
                else:
                    mode = "agonist"
            pos = 0 if mode == "agonist" else 1
            keep = (mt[idx] == pos) | (mt[idx] == 2)
            if not np.any(keep):
                continue
            yt_raw = mt[idx][keep]
            yp_raw = mp[idx][keep]
            yt = np.where(yt_raw == pos, 0, 1).astype(np.int64)
            yp = np.full(yt.shape, -1, dtype=np.int64)
            yp[yp_raw == pos] = 0
            yp[yp_raw == 2] = 1
            positive_name = mode
            branch_name = "mechanism"
        else:
            keep = (nt[idx] >= 0) & (nt[idx] <= 1)
            if not np.any(keep):
                continue
            yt = nt[idx][keep].astype(np.int64)
            yp = npred[idx][keep].astype(np.int64)
            positive_name = "active"
            branch_name = "non-mechanism"
        labels = [0, 1]
        prec, rec, f1, sup = precision_recall_fscore_support(
            yt, yp, labels=labels, average=None, zero_division=0
        )

        def _present(val: float, support: float) -> float:
            return float(val) if support > 0 else float("nan")

        out[pname] = {
            "branch": branch_name,
            "positive_name": positive_name,
            "precision_pos": _present(prec[0], sup[0]),
            "recall_pos": _present(rec[0], sup[0]),
            "f1_pos": _present(f1[0], sup[0]),
            "support_pos": float(sup[0]),
            "precision_inactive": _present(prec[1], sup[1]),
            "recall_inactive": _present(rec[1], sup[1]),
            "f1_inactive": _present(f1[1], sup[1]),
            "support_inactive": float(sup[1]),
            "acc": float(accuracy_score(yt, yp)) if yt.size else float("nan"),
            "f1_macro": float(f1_score(yt, yp, labels=labels, average="macro", zero_division=0)),
        }
    return out


def _aggregate_per_protocol_binary(per_iter: List[dict]) -> List[dict]:
    """Mean ± std of per-protocol 2-class metrics across MC iterations."""
    names: List[str] = []
    seen = set()
    for block in per_iter:
        for name in block or {}:
            if name not in seen:
                seen.add(name)
                names.append(name)
    metric_keys = (
        "precision_pos",
        "recall_pos",
        "f1_pos",
        "support_pos",
        "precision_inactive",
        "recall_inactive",
        "f1_inactive",
        "support_inactive",
        "acc",
        "f1_macro",
    )
    rows: List[dict] = []
    for name in names:
        samples = [block[name] for block in per_iter if block and name in block]
        if not samples:
            continue
        agg = {
            "protocol": name,
            "branch": samples[0].get("branch", ""),
            "positive_name": samples[0].get("positive_name", "active"),
        }
        for key in metric_keys:
            vals = []
            for sample in samples:
                x = _metric_to_float(sample.get(key, float("nan")))
                if math.isfinite(x):
                    vals.append(x)
            if not vals:
                agg[key] = {"mean": None, "std": None, "n": 0}
            elif len(vals) == 1:
                agg[key] = {"mean": vals[0], "std": 0.0, "n": 1}
            else:
                arr = np.asarray(vals, dtype=np.float64)
                agg[key] = {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)), "n": int(arr.size)}
        rows.append(agg)
    rows.sort(key=lambda r: (0 if r["branch"] == "mechanism" else 1, r["protocol"]))
    return rows


def log_and_save_branch_mc_summary(mc_metrics, result_dir: Path):
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    n = min(len(mc_metrics.get("val", [])), len(mc_metrics.get("test", [])))
    if n == 0:
        logging.warning("MC summary: no per-iteration metrics to aggregate.")
        return
    s_val = summarize_branch_mc_rows(mc_metrics["val"][:n])
    s_te = summarize_branch_mc_rows(mc_metrics["test"][:n])
    n_excl = len(mc_metrics.get("excluded") or [])
    has_ex = n_excl == n and n > 0
    s_ex = summarize_branch_mc_rows(mc_metrics["excluded"][:n]) if has_ex else None
    n_dc = len(mc_metrics.get("dropped_cc2") or [])
    has_dc = n_dc == n and n > 0
    s_dc = summarize_branch_mc_rows(mc_metrics["dropped_cc2"][:n]) if has_dc else None
    n_tep = len(mc_metrics.get("test_external_protocol") or [])
    has_tep = n_tep == n and n > 0
    s_tep = summarize_branch_mc_rows(mc_metrics["test_external_protocol"][:n]) if has_tep else None
    tep_proto_note = ""
    if has_tep:
        names = []
        for r in mc_metrics["test_external_protocol"][:n]:
            p = (r or {}).get("external_protocol_names")
            if p:
                names.append(str(p))
        if names:
            tep_proto_note = names[0]
    ext_lopac_rows = list(mc_metrics.get("external_lopac") or [])
    ext_lopac_ens = list(mc_metrics.get("external_lopac_ensemble") or [])
    if ext_lopac_rows or ext_lopac_ens:
        write_external_lopac_metrics_tables(ext_lopac_rows, result_dir, ensemble_rows=ext_lopac_ens)

    def fmt_ms(d, k):
        m = d[k]
        if m["n"] == 0:
            return "n/a"
        mu, sd = m["mean"], m["std"]
        if mu is None:
            return "n/a"
        if m["n"] == 1 or sd == 0.0:
            return f"{mu:.4f}"
        return f"{mu:.4f} ± {sd:.4f}"

    def fmt_n(d, k):
        """Mean ± std for integer counts (support)."""
        m = d[k]
        if m["n"] == 0:
            return "n/a"
        mu, sd = m["mean"], m["std"]
        if mu is None:
            return "n/a"
        if m["n"] == 1 or sd == 0.0 or not math.isfinite(sd):
            return f"{mu:.0f}"
        return f"{mu:.0f} ± {sd:.0f}"

    lines = ["", "=" * 70, f"BRANCH MC SUMMARY  (N = {n} iterations)", "=" * 70, "", "VAL:",]
    for k in MC_SUMMARY_KEYS:
        lines.append(f"  {k:36s}  {fmt_ms(s_val, k)}")
    lines.extend(["", "TEST:",])
    for k in MC_SUMMARY_KEYS:
        lines.append(f"  {k:36s}  {fmt_ms(s_te, k)}")
    if has_ex and s_ex is not None:
        lines.extend(
            [
                "",
                "EXCLUDED (activity_label_cc2==-1; preds by Mode / branch_is_mech; not in MC balanced pool):",
            ]
        )
        for k in MC_SUMMARY_KEYS:
            lines.append(f"  {k:36s}  {fmt_ms(s_ex, k)}")
    if has_dc and s_dc is not None:
        lines.extend(
            [
                "",
                "DROPPED CC2 (Curve_class2 outside training whitelist; outcome-only ref.; same preds as test):",
            ]
        )
        for k in MC_SUMMARY_KEYS:
            lines.append(f"  {k:36s}  {fmt_ms(s_dc, k)}")
    if has_tep and s_tep is not None:
        lines.extend(
            [
                "",
                "TEST (external-protocol Tox21 slice"
                + (f"; {tep_proto_note}" if tep_proto_note else "")
                + "; held-out MC test chemicals for --external-protocol only):",
            ]
        )
        for k in MC_SUMMARY_KEYS:
            lines.append(f"  {k:36s}  {fmt_ms(s_tep, k)}")
    if ext_lopac_rows or ext_lopac_ens:
        lines.extend(
            [
                "",
                "EXTERNAL LOPAC (labeled; collapse_outcome; P(active) threshold):",
                "  Per-iteration mean ± SD below; ensemble = MC-averaged probabilities scored once.",
            ]
        )
        iter_only = [r for r in ext_lopac_rows if r.get("source") == "iteration"]
        thr_vals = sorted({float(r["threshold"]) for r in iter_only + ext_lopac_ens})
        for branch in ("mechanism", "nonmechanism"):
            for thr in thr_vals:
                sub = [
                    r
                    for r in iter_only
                    if r.get("branch") == branch and abs(float(r["threshold"]) - thr) < 1e-12
                ]
                ens_sub = [
                    r
                    for r in ext_lopac_ens
                    if r.get("branch") == branch and abs(float(r["threshold"]) - thr) < 1e-12
                ]
                if not sub and not ens_sub:
                    continue
                lines.append(f"  [{branch} @ P>={thr:g}]")
                if sub:
                    for key in ("auroc", "sensitivity", "specificity", "balanced_accuracy"):
                        vals = [
                            float(r[key])
                            for r in sub
                            if r.get(key) is not None and math.isfinite(float(r[key]))
                        ]
                        if not vals:
                            lines.append(f"    {key:24s}  n/a")
                        elif len(vals) == 1:
                            lines.append(f"    {key:24s}  {vals[0]:.4f}")
                        else:
                            arr = np.asarray(vals, dtype=np.float64)
                            lines.append(
                                f"    {key:24s}  {arr.mean():.4f} ± {arr.std(ddof=1):.4f}  (n={len(vals)})"
                            )
                    n0 = sub[0]
                    lines.append(
                        f"    {'N / n_active':24s}  {int(n0.get('N') or 0)} / {int(n0.get('n_active') or 0)}"
                    )
                if ens_sub:
                    e0 = ens_sub[0]
                    lines.append(
                        "    ensemble: "
                        f"AUROC={float(e0.get('auroc', float('nan'))):.4f}  "
                        f"sens={float(e0.get('sensitivity', float('nan'))):.4f}  "
                        f"spec={float(e0.get('specificity', float('nan'))):.4f}  "
                        f"BA={float(e0.get('balanced_accuracy', float('nan'))):.4f}"
                    )
    lines.append("")

    def _cls_line(label, pkey, rkey, fkey, supkey, sdict):
        return (
            f"  {label:14s}  P={fmt_ms(sdict, pkey):16s}  R={fmt_ms(sdict, rkey):16s}  F1={fmt_ms(sdict, fkey):16s}  "
            f"n={fmt_n(sdict, supkey)}"
        )

    final_rep = [
        "",
        "=" * 70,
        f"FINAL CLASSIFICATION REPORT  (mean ± std over {n} MC iterations)",
        "=" * 70,
        "",
        "Per-iteration metrics are macro / per-class on that iteration’s val/test split.",
        "Below averages those iteration-level scalars (not metrics recomputed on a single pooled test set).",
        "n = sklearn support (true count per class) per iteration; mean ± std across MC iterations.",
        "",
        "PARTITIONING: each MC iteration uses mc_balanced_pool_then_split_smiles(seed=SEED+mc_iter):",
        "  • Same full_pool_df every iter; default BRANCH_PER_PROTOCOL_BALANCE=True balances inactive:active",
        "    separately within each Protocol_name, then pools all protocols.",
        "  • BRANCH_TRAIN_LOSS_BRANCHES only gates CE (does not drop the other Mode from the balanced pool).",
        "  • With MC_ACTIVE_SAMPLE_FRAC=1.0 all actives in each included protocol are kept.",
        "  • Inactives are resampled each iter (up to inactive_ratio × n_actives in that protocol).",
        "  • Train/val/test = disjoint SMILES from the balanced pool (default 70/15/15 of unique SMILES).",
        "  • MC_ACTIVE_SAMPLE_FRAC < 1.0 also subsamples actives in each protocol subset.",
        "  • BRANCH_PER_PROTOCOL_BALANCE=False → legacy global balance across the (scoped) pool.",
        "Ensemble CSV averages predictions only over iterations where each (SMILES, Protocol) was in test",
        "(see n_mc_contributions vs n_mc_iterations_config). See branch_mc_test_sets_per_iter.csv.",
        "",
        "--- VAL ---",
        "",
        "BINARY ACTIVITY (inactive vs active; p_active from mech + non-mech heads — no top-level activity head)",
        _cls_line("inactive", "activity_precision_inactive", "activity_recall_inactive", "activity_f1_inactive", "activity_support_inactive", s_val),
        _cls_line("active", "activity_precision_active", "activity_recall_active", "activity_f1_active", "activity_support_active", s_val),
        f"  {'overall acc':14s}  {fmt_ms(s_val, 'activity_acc'):>16s}  "
        f"AUROC={fmt_ms(s_val, 'activity_auroc'):>16s}  F1(bin)={fmt_ms(s_val, 'activity_f1_binary')}",
        "",
        "MECHANISM HEAD (3-class; mechanism Mode: agonist / antagonist / inactive; cytotoxic not supervised)",
        _cls_line("agonist", "mech_precision_agonist", "mech_recall_agonist", "mech_f1_agonist", "mech_support_agonist", s_val),
        _cls_line("antagonist", "mech_precision_antagonist", "mech_recall_antagonist", "mech_f1_antagonist", "mech_support_antagonist", s_val),
        _cls_line("inactive", "mech_precision_inactive", "mech_recall_inactive", "mech_f1_inactive", "mech_support_inactive", s_val),
        f"  {'3-class acc':14s}  {fmt_ms(s_val, 'mech_branch_3class_acc'):>16s}  "
        f"macro-F1={fmt_ms(s_val, 'mech_branch_3class_f1_macro')}",
        "",
        "NON-MECHANISM HEAD (2-class; Mode on non-mech branch)",
        _cls_line("active", "nonmech_precision_active", "nonmech_recall_active", "nonmech_f1_active", "nonmech_support_active", s_val),
        _cls_line(
            "inactive",
            "nonmech_precision_inactive",
            "nonmech_recall_inactive",
            "nonmech_f1_inactive",
            "nonmech_support_inactive",
            s_val,
        ),
        f"  {'2-class acc':14s}  {fmt_ms(s_val, 'nonmech_head_acc'):>16s}  "
        f"macro-F1={fmt_ms(s_val, 'nonmech_branch_2class_f1_macro')}",
        "",
        "--- TEST ---",
        "",
        "BINARY ACTIVITY (inactive vs active; p_active from mech + non-mech heads — no top-level activity head)",
        _cls_line("inactive", "activity_precision_inactive", "activity_recall_inactive", "activity_f1_inactive", "activity_support_inactive", s_te),
        _cls_line("active", "activity_precision_active", "activity_recall_active", "activity_f1_active", "activity_support_active", s_te),
        f"  {'overall acc':14s}  {fmt_ms(s_te, 'activity_acc'):>16s}  "
        f"AUROC={fmt_ms(s_te, 'activity_auroc'):>16s}  F1(bin)={fmt_ms(s_te, 'activity_f1_binary')}",
        "",
        "MECHANISM HEAD (3-class; mechanism Mode: agonist / antagonist / inactive; cytotoxic not supervised)",
        _cls_line("agonist", "mech_precision_agonist", "mech_recall_agonist", "mech_f1_agonist", "mech_support_agonist", s_te),
        _cls_line("antagonist", "mech_precision_antagonist", "mech_recall_antagonist", "mech_f1_antagonist", "mech_support_antagonist", s_te),
        _cls_line("inactive", "mech_precision_inactive", "mech_recall_inactive", "mech_f1_inactive", "mech_support_inactive", s_te),
        f"  {'3-class acc':14s}  {fmt_ms(s_te, 'mech_branch_3class_acc'):>16s}  "
        f"macro-F1={fmt_ms(s_te, 'mech_branch_3class_f1_macro')}",
        "",
        "NON-MECHANISM HEAD (2-class; Mode on non-mech branch)",
        _cls_line("active", "nonmech_precision_active", "nonmech_recall_active", "nonmech_f1_active", "nonmech_support_active", s_te),
        _cls_line(
            "inactive",
            "nonmech_precision_inactive",
            "nonmech_recall_inactive",
            "nonmech_f1_inactive",
            "nonmech_support_inactive",
            s_te,
        ),
        f"  {'2-class acc':14s}  {fmt_ms(s_te, 'nonmech_head_acc'):>16s}  "
        f"macro-F1={fmt_ms(s_te, 'nonmech_branch_2class_f1_macro')}",
        "",
    ]
    per_protocol_rows = _aggregate_per_protocol_binary(mc_metrics.get("test_per_protocol") or [])
    if per_protocol_rows:
        def _fmt_proto(stat):
            if not stat or stat.get("n", 0) == 0 or stat.get("mean") is None:
                return "n/a"
            mu, sd = stat["mean"], stat["std"]
            if sd is None or not math.isfinite(sd):
                sd = 0.0
            return f"{mu:.4f} ± {sd:.4f}"

        def _fmt_proto_n(stat):
            if not stat or stat.get("n", 0) == 0 or stat.get("mean") is None:
                return "n/a"
            mu, sd = stat["mean"], stat["std"]
            if sd is None or not math.isfinite(sd):
                sd = 0.0
            return f"{mu:.0f} ± {sd:.0f}"

        final_rep.extend(
            [
                "--- TEST PER PROTOCOL (2-class; mean ± std over MC test folds) ---",
                "",
                "Same argmax test folds as TEST above, split by protocol.",
                "Mechanism: Mode class versus inactive (agonist or antagonist, not both).",
                "Non-mechanism: active versus inactive.",
                "n = true count of that class in the iteration’s test fold.",
                "",
            ]
        )
        for row in per_protocol_rows:
            pos = str(row["positive_name"])
            final_rep.append(f"{row['protocol']}  ({row['branch']})")
            final_rep.append(
                f"  {pos:14s}  P={_fmt_proto(row['precision_pos']):16s}  "
                f"R={_fmt_proto(row['recall_pos']):16s}  F1={_fmt_proto(row['f1_pos']):16s}  "
                f"n={_fmt_proto_n(row['support_pos'])}"
            )
            final_rep.append(
                f"  {'inactive':14s}  P={_fmt_proto(row['precision_inactive']):16s}  "
                f"R={_fmt_proto(row['recall_inactive']):16s}  F1={_fmt_proto(row['f1_inactive']):16s}  "
                f"n={_fmt_proto_n(row['support_inactive'])}"
            )
            final_rep.append(
                f"  {'2-class acc':14s}  {_fmt_proto(row['acc']):>16s}  "
                f"macro-F1={_fmt_proto(row['f1_macro'])}"
            )
            final_rep.append("")
        proto_path = result_dir / "branch_mc_test_per_protocol.tsv"
        with proto_path.open("w", encoding="utf-8") as fh:
            fh.write(
                "protocol\tactive_p\tactive_r\tactive_f1\tN\t"
                "inactive_p\tinactive_r\tinactive_f1\tN\tacc\tmacro-F1\n"
            )
            for row in per_protocol_rows:
                fh.write(
                    "\t".join(
                        [
                            str(row["protocol"]),
                            _fmt_proto(row["precision_pos"]),
                            _fmt_proto(row["recall_pos"]),
                            _fmt_proto(row["f1_pos"]),
                            _fmt_proto_n(row["support_pos"]),
                            _fmt_proto(row["precision_inactive"]),
                            _fmt_proto(row["recall_inactive"]),
                            _fmt_proto(row["f1_inactive"]),
                            _fmt_proto_n(row["support_inactive"]),
                            _fmt_proto(row["acc"]),
                            _fmt_proto(row["f1_macro"]),
                        ]
                    )
                    + "\n"
                )
        logging.info(
            "Wrote per-protocol 2-class test table: %s (%s protocols). "
            "active_* is the Mode class on mechanism protocols and active on non-mechanism protocols. "
            "The first N is the active-class test count; the second N is the inactive-class test count.",
            proto_path,
            f"{len(per_protocol_rows):,}",
        )
    final_rep.extend(
        [
        "Flat outcome reference (from val_*_outcome_report; mech3_* = flat from 3-class mech head + nonmech2 binary)",
        f"  {'mech3_acc':14s}  val={fmt_ms(s_val, 'mech3_acc'):>16s}  test={fmt_ms(s_te, 'mech3_acc')}",
        f"  {'mech3_f1_macro':14s}  val={fmt_ms(s_val, 'mech3_f1_macro'):>16s}  test={fmt_ms(s_te, 'mech3_f1_macro')}",
        f"  {'nonmech2_acc':14s}  val={fmt_ms(s_val, 'nonmech2_acc'):>16s}  test={fmt_ms(s_te, 'nonmech2_acc')}",
        f"  {'nonmech2_f1':14s}  val={fmt_ms(s_val, 'nonmech2_f1'):>16s}  test={fmt_ms(s_te, 'nonmech2_f1')}",
        "",
        ]
    )
    if has_tep and s_tep is not None:
        final_rep.extend(
            [
                "--- TEST (external-protocol Tox21 slice"
                + (f"; {tep_proto_note}" if tep_proto_note else "")
                + ") ---",
                "",
                "Same metrics as TEST, restricted to MC test rows matching --external-protocol "
                "(held-out Tox21 chemicals for that assay; not external DSSTox scoring).",
                "",
                "BINARY ACTIVITY (inactive vs active; p_active from mech + non-mech heads — no top-level activity head)",
                _cls_line(
                    "inactive",
                    "activity_precision_inactive",
                    "activity_recall_inactive",
                    "activity_f1_inactive",
                    "activity_support_inactive",
                    s_tep,
                ),
                _cls_line(
                    "active",
                    "activity_precision_active",
                    "activity_recall_active",
                    "activity_f1_active",
                    "activity_support_active",
                    s_tep,
                ),
                f"  {'overall acc':14s}  {fmt_ms(s_tep, 'activity_acc'):>16s}  "
                f"AUROC={fmt_ms(s_tep, 'activity_auroc'):>16s}  F1(bin)={fmt_ms(s_tep, 'activity_f1_binary')}",
                "",
                "MECHANISM HEAD (3-class; mechanism Mode: agonist / antagonist / inactive; cytotoxic not supervised)",
                _cls_line(
                    "agonist",
                    "mech_precision_agonist",
                    "mech_recall_agonist",
                    "mech_f1_agonist",
                    "mech_support_agonist",
                    s_tep,
                ),
                _cls_line(
                    "antagonist",
                    "mech_precision_antagonist",
                    "mech_recall_antagonist",
                    "mech_f1_antagonist",
                    "mech_support_antagonist",
                    s_tep,
                ),
                _cls_line(
                    "inactive",
                    "mech_precision_inactive",
                    "mech_recall_inactive",
                    "mech_f1_inactive",
                    "mech_support_inactive",
                    s_tep,
                ),
                f"  {'3-class acc':14s}  {fmt_ms(s_tep, 'mech_branch_3class_acc'):>16s}  "
                f"macro-F1={fmt_ms(s_tep, 'mech_branch_3class_f1_macro')}",
                "",
                "NON-MECHANISM HEAD (2-class; Mode on non-mech branch)",
                _cls_line(
                    "active",
                    "nonmech_precision_active",
                    "nonmech_recall_active",
                    "nonmech_f1_active",
                    "nonmech_support_active",
                    s_tep,
                ),
                _cls_line(
                    "inactive",
                    "nonmech_precision_inactive",
                    "nonmech_recall_inactive",
                    "nonmech_f1_inactive",
                    "nonmech_support_inactive",
                    s_tep,
                ),
                f"  {'2-class acc':14s}  {fmt_ms(s_tep, 'nonmech_head_acc'):>16s}  "
                f"macro-F1={fmt_ms(s_tep, 'nonmech_branch_2class_f1_macro')}",
                "",
                "Flat outcome reference",
                f"  {'mech3_acc':14s}  {fmt_ms(s_tep, 'mech3_acc'):>16s}",
                f"  {'mech3_f1_macro':14s}  {fmt_ms(s_tep, 'mech3_f1_macro'):>16s}",
                f"  {'nonmech2_acc':14s}  {fmt_ms(s_tep, 'nonmech2_acc'):>16s}",
                f"  {'nonmech2_f1':14s}  {fmt_ms(s_tep, 'nonmech2_f1'):>16s}",
                "",
            ]
        )
    if has_ex and s_ex is not None:
        final_rep.extend(
            [
                "--- EXCLUDED (MC-pool holdout; same threshold as test) ---",
                "",
                "BINARY ACTIVITY (inactive vs active; many rows have activity_true=-1 — subset metrics may be n/a)",
                _cls_line("inactive", "activity_precision_inactive", "activity_recall_inactive", "activity_f1_inactive", "activity_support_inactive", s_ex),
                _cls_line("active", "activity_precision_active", "activity_recall_active", "activity_f1_active", "activity_support_active", s_ex),
                f"  {'overall acc':14s}  {fmt_ms(s_ex, 'activity_acc'):>16s}  "
                f"AUROC={fmt_ms(s_ex, 'activity_auroc'):>16s}  F1(bin)={fmt_ms(s_ex, 'activity_f1_binary')}",
                "",
                "MECHANISM HEAD (3-class; mechanism Mode rows only)",
                _cls_line("agonist", "mech_precision_agonist", "mech_recall_agonist", "mech_f1_agonist", "mech_support_agonist", s_ex),
                _cls_line("antagonist", "mech_precision_antagonist", "mech_recall_antagonist", "mech_f1_antagonist", "mech_support_antagonist", s_ex),
                _cls_line("inactive", "mech_precision_inactive", "mech_recall_inactive", "mech_f1_inactive", "mech_support_inactive", s_ex),
                f"  {'3-class acc':14s}  {fmt_ms(s_ex, 'mech_branch_3class_acc'):>16s}  "
                f"macro-F1={fmt_ms(s_ex, 'mech_branch_3class_f1_macro')}",
                "",
                "NON-MECHANISM HEAD (2-class; non-mech Mode rows only)",
                _cls_line("active", "nonmech_precision_active", "nonmech_recall_active", "nonmech_f1_active", "nonmech_support_active", s_ex),
                _cls_line(
                    "inactive",
                    "nonmech_precision_inactive",
                    "nonmech_recall_inactive",
                    "nonmech_f1_inactive",
                    "nonmech_support_inactive",
                    s_ex,
                ),
                f"  {'2-class acc':14s}  {fmt_ms(s_ex, 'nonmech_head_acc'):>16s}  "
                f"macro-F1={fmt_ms(s_ex, 'nonmech_branch_2class_f1_macro')}",
                "",
                "Flat outcome reference",
                f"  {'mech3_acc':14s}  {fmt_ms(s_ex, 'mech3_acc'):>16s}",
                f"  {'mech3_f1_macro':14s}  {fmt_ms(s_ex, 'mech3_f1_macro'):>16s}",
                f"  {'nonmech2_acc':14s}  {fmt_ms(s_ex, 'nonmech2_acc'):>16s}",
                f"  {'nonmech2_f1':14s}  {fmt_ms(s_ex, 'nonmech2_f1'):>16s}",
                "",
            ]
        )
    final_text = "\n".join(final_rep)
    lines.extend(final_rep)
    text = "\n".join(lines)
    logging.info(text)

    summary_json = {
        "n_iterations": n,
        "keys": list(MC_SUMMARY_KEYS),
        "val": s_val,
        "test": s_te,
        "excluded_mc_pool_holdout": s_ex if has_ex else None,
        "dropped_cc2_whitelist_holdout": s_dc if has_dc else None,
        "test_external_protocol": s_tep if has_tep else None,
        "test_external_protocol_names": tep_proto_note or None,
        "external_lopac_per_iteration_n": len([r for r in ext_lopac_rows if r.get("source") == "iteration"]),
        "external_lopac_ensemble": ext_lopac_ens or None,
        "final_classification_report_avg": {
            "note": "Mean ± std of per-iteration scores (average of iter-wise metrics, not pooled predictions).",
            "val": {
                "activity_per_class": {k: s_val[k] for k in MC_SUMMARY_ACTIVITY_CLASS_KEYS},
                "activity_support_per_class": {k: s_val[k] for k in MC_SUMMARY_ACTIVITY_SUPPORT_KEYS},
                "activity_overall": {k: s_val[k] for k in ("activity_acc", "activity_auroc", "activity_f1_binary")},
                "mechanism_on_true_actives_per_class": {k: s_val[k] for k in MC_SUMMARY_MECH_CLASS_KEYS},
                "mechanism_support_per_class": {k: s_val[k] for k in MC_SUMMARY_MECH_SUPPORT_KEYS},
                "mechanism_overall": {k: s_val[k] for k in ("mech_branch_3class_acc", "mech_branch_3class_f1_macro")},
                "nonmechanism_per_class": {k: s_val[k] for k in MC_SUMMARY_NONMECH_CLASS_KEYS},
                "nonmechanism_support_per_class": {k: s_val[k] for k in MC_SUMMARY_NONMECH_SUPPORT_KEYS},
                "nonmechanism_overall": {
                    k: s_val[k]
                    for k in ("nonmech_head_acc", "nonmech_branch_2class_f1_macro", "nonmech_head_f1_binary")
                },
            },
            "test": {
                "activity_per_class": {k: s_te[k] for k in MC_SUMMARY_ACTIVITY_CLASS_KEYS},
                "activity_support_per_class": {k: s_te[k] for k in MC_SUMMARY_ACTIVITY_SUPPORT_KEYS},
                "activity_overall": {k: s_te[k] for k in ("activity_acc", "activity_auroc", "activity_f1_binary")},
                "mechanism_on_true_actives_per_class": {k: s_te[k] for k in MC_SUMMARY_MECH_CLASS_KEYS},
                "mechanism_support_per_class": {k: s_te[k] for k in MC_SUMMARY_MECH_SUPPORT_KEYS},
                "mechanism_overall": {k: s_te[k] for k in ("mech_branch_3class_acc", "mech_branch_3class_f1_macro")},
                "nonmechanism_per_class": {k: s_te[k] for k in MC_SUMMARY_NONMECH_CLASS_KEYS},
                "nonmechanism_support_per_class": {k: s_te[k] for k in MC_SUMMARY_NONMECH_SUPPORT_KEYS},
                "nonmechanism_overall": {
                    k: s_te[k]
                    for k in ("nonmech_head_acc", "nonmech_branch_2class_f1_macro", "nonmech_head_f1_binary")
                },
            },
        },
        "per_iteration": [],
    }
    if has_ex and s_ex is not None:
        summary_json["final_classification_report_avg"]["excluded"] = {
            "activity_per_class": {k: s_ex[k] for k in MC_SUMMARY_ACTIVITY_CLASS_KEYS},
            "activity_support_per_class": {k: s_ex[k] for k in MC_SUMMARY_ACTIVITY_SUPPORT_KEYS},
            "activity_overall": {k: s_ex[k] for k in ("activity_acc", "activity_auroc", "activity_f1_binary")},
            "mechanism_on_true_actives_per_class": {k: s_ex[k] for k in MC_SUMMARY_MECH_CLASS_KEYS},
            "mechanism_support_per_class": {k: s_ex[k] for k in MC_SUMMARY_MECH_SUPPORT_KEYS},
            "mechanism_overall": {k: s_ex[k] for k in ("mech_branch_3class_acc", "mech_branch_3class_f1_macro")},
            "nonmechanism_per_class": {k: s_ex[k] for k in MC_SUMMARY_NONMECH_CLASS_KEYS},
            "nonmechanism_support_per_class": {k: s_ex[k] for k in MC_SUMMARY_NONMECH_SUPPORT_KEYS},
            "nonmechanism_overall": {
                k: s_ex[k] for k in ("nonmech_head_acc", "nonmech_branch_2class_f1_macro", "nonmech_head_f1_binary")
            },
        }
    if has_tep and s_tep is not None:
        summary_json["final_classification_report_avg"]["test_external_protocol"] = {
            "activity_per_class": {k: s_tep[k] for k in MC_SUMMARY_ACTIVITY_CLASS_KEYS},
            "activity_support_per_class": {k: s_tep[k] for k in MC_SUMMARY_ACTIVITY_SUPPORT_KEYS},
            "activity_overall": {k: s_tep[k] for k in ("activity_acc", "activity_auroc", "activity_f1_binary")},
            "mechanism_on_true_actives_per_class": {k: s_tep[k] for k in MC_SUMMARY_MECH_CLASS_KEYS},
            "mechanism_support_per_class": {k: s_tep[k] for k in MC_SUMMARY_MECH_SUPPORT_KEYS},
            "mechanism_overall": {k: s_tep[k] for k in ("mech_branch_3class_acc", "mech_branch_3class_f1_macro")},
            "nonmechanism_per_class": {k: s_tep[k] for k in MC_SUMMARY_NONMECH_CLASS_KEYS},
            "nonmechanism_support_per_class": {k: s_tep[k] for k in MC_SUMMARY_NONMECH_SUPPORT_KEYS},
            "nonmechanism_overall": {
                k: s_tep[k]
                for k in ("nonmech_head_acc", "nonmech_branch_2class_f1_macro", "nonmech_head_f1_binary")
            },
        }
    for i in range(n):
        entry = {
            "mc_iter": i,
            "val": {k: _metric_to_float(mc_metrics["val"][i].get(k)) for k in MC_SUMMARY_KEYS},
            "test": {k: _metric_to_float(mc_metrics["test"][i].get(k)) for k in MC_SUMMARY_KEYS},
        }
        if has_ex:
            entry["excluded"] = {k: _metric_to_float(mc_metrics["excluded"][i].get(k)) for k in MC_SUMMARY_KEYS}
        if has_dc:
            entry["dropped_cc2"] = {k: _metric_to_float(mc_metrics["dropped_cc2"][i].get(k)) for k in MC_SUMMARY_KEYS}
        if has_tep:
            entry["test_external_protocol"] = {
                k: _metric_to_float(mc_metrics["test_external_protocol"][i].get(k)) for k in MC_SUMMARY_KEYS
            }
        summary_json["per_iteration"].append(entry)

    def _sanitize(o):
        if isinstance(o, dict):
            return {k: _sanitize(v) for k, v in o.items()}
        if isinstance(o, list):
            return [_sanitize(v) for v in o]
        if isinstance(o, (np.floating, np.integer)):
            o = float(o)
        if isinstance(o, float) and not math.isfinite(o):
            return None
        return o

    jpath = result_dir / "branch_mc_summary.json"
    with open(jpath, "w") as f:
        json.dump(_sanitize(summary_json), f, indent=2)
    logging.info(f"Wrote MC summary JSON: {jpath}")
    csv_path = result_dir / "branch_mc_per_iteration.csv"
    header = ["mc_iter"] + [f"val_{k}" for k in MC_SUMMARY_KEYS] + [f"test_{k}" for k in MC_SUMMARY_KEYS]
    if has_ex:
        header += [f"excluded_{k}" for k in MC_SUMMARY_KEYS]
    if has_tep:
        header += [f"test_ext_proto_{k}" for k in MC_SUMMARY_KEYS]
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i in range(n):
            row = [i]
            for k in MC_SUMMARY_KEYS:
                x = _metric_to_float(mc_metrics["val"][i].get(k, float("nan")))
                row.append("" if not math.isfinite(x) else round(x, 4))
            for k in MC_SUMMARY_KEYS:
                x = _metric_to_float(mc_metrics["test"][i].get(k, float("nan")))
                row.append("" if not math.isfinite(x) else round(x, 4))
            if has_ex:
                for k in MC_SUMMARY_KEYS:
                    x = _metric_to_float(mc_metrics["excluded"][i].get(k, float("nan")))
                    row.append("" if not math.isfinite(x) else round(x, 4))
            if has_tep:
                for k in MC_SUMMARY_KEYS:
                    x = _metric_to_float(mc_metrics["test_external_protocol"][i].get(k, float("nan")))
                    row.append("" if not math.isfinite(x) else round(x, 4))
            w.writerow(row)
    logging.info(f"Wrote per-iteration metrics CSV: {csv_path}")
    (result_dir / "branch_mc_summary.txt").write_text(text + "\n", encoding="utf-8")
    logging.info(f"Wrote MC summary text: {result_dir / 'branch_mc_summary.txt'}")
    final_path = result_dir / "branch_mc_final_classification_report.txt"
    final_path.write_text(final_text + "\n", encoding="utf-8")
    logging.info(
        f"Wrote final classification report (MC-averaged binary activity, 3-class mechanism, 2-class non-mech head): {final_path}"
    )


BRANCH_MC_SHARD_STATE_FILENAME = "branch_mc_shard_state.pkl"
BRANCH_MC_SHARD_WORKER_ENV = "BRANCH_MC_SHARD_WORKER"
_MC_ORCHESTRATOR_STRIP_FLAGS = frozenset(
    {
        "--mc-parallel-gpus",
        "--mc-parallel-gpu-ids",
        "--mc-shard-index",
        "--mc-num-shards",
        "--mc-iter-start",
        "--mc-iter-end",
    }
)


def mc_shard_bounds_for_index(shard_index: int, num_shards: int, n_mc: int) -> Tuple[int, int]:
    """Inclusive-start, exclusive-end MC iter indices for ``shard_index`` of ``num_shards``."""
    if num_shards < 1:
        raise ValueError(f"mc_num_shards must be >= 1, got {num_shards}")
    if shard_index < 0 or shard_index >= num_shards:
        raise ValueError(f"mc_shard_index must be in [0, {num_shards}), got {shard_index}")
    n_mc = int(n_mc)
    if n_mc < 1:
        raise ValueError(f"N_MC_ITERATIONS must be >= 1, got {n_mc}")
    base, rem = divmod(n_mc, num_shards)
    sizes = [base + (1 if i < rem else 0) for i in range(num_shards)]
    start = sum(sizes[:shard_index])
    end = start + sizes[shard_index]
    return int(start), int(end)


def resolve_mc_iter_range(
    n_mc: int,
    *,
    mc_iter_start: Optional[int] = None,
    mc_iter_end: Optional[int] = None,
    mc_shard_index: Optional[int] = None,
    mc_num_shards: Optional[int] = None,
) -> Tuple[int, int]:
    """Resolve ``[start, end)`` MC iteration range (global iter indices)."""
    n_mc = int(n_mc)
    if mc_shard_index is not None or mc_num_shards is not None:
        if mc_shard_index is None or mc_num_shards is None:
            raise ValueError("Pass both --mc-shard-index and --mc-num-shards, or neither.")
        if mc_iter_start is not None or mc_iter_end is not None:
            raise ValueError("Pass either --mc-shard-index/--mc-num-shards or --mc-iter-start/--mc-iter-end, not both.")
        return mc_shard_bounds_for_index(int(mc_shard_index), int(mc_num_shards), n_mc)
    start = 0 if mc_iter_start is None else int(mc_iter_start)
    end = n_mc if mc_iter_end is None else int(mc_iter_end)
    if start < 0 or end > n_mc or start >= end:
        raise ValueError(f"Invalid MC iter range [{start}, {end}) for N_MC_ITERATIONS={n_mc}")
    return start, end


def _branch_prob_accum_to_dict(accum) -> Dict:
    return {k: dict(v) for k, v in dict(accum).items()}


def _branch_prob_accum_from_dict(d: Dict):
    out = defaultdict(
        lambda: {"p_mech": [], "branch_true": None, "outcome_true": None, "cas": "", "sample_name": ""}
    )
    for k, v in d.items():
        out[k] = dict(v)
    return out


def _branch_nonmech_accum_from_dict(d: Dict):
    out = defaultdict(
        lambda: {"p_nonmech": [], "branch_true": None, "outcome_true": None, "cas": "", "sample_name": ""}
    )
    for k, v in d.items():
        out[k] = dict(v)
    return out


def _test_pred_accum_to_dict(accum) -> Dict:
    return {k: dict(v) for k, v in dict(accum).items()}


def _test_pred_accum_from_dict(d: Dict):
    out = defaultdict(_make_test_pred_accum)
    for k, v in d.items():
        out[k] = dict(v)
    return out


def _merge_welford_stats(n1: int, mean1: float, m2_1: float, n2: int, mean2: float, m2_2: float) -> Tuple[int, float, float]:
    """Combine two Welford accumulators (same count semantics as :func:`_welford_update`)."""
    n1, n2 = int(n1), int(n2)
    if n2 <= 0:
        return n1, float(mean1), float(m2_1)
    if n1 <= 0:
        return n2, float(mean2), float(m2_2)
    n = n1 + n2
    delta = float(mean2) - float(mean1)
    mean = float(mean1) + delta * float(n2) / float(n)
    m2 = float(m2_1) + float(m2_2) + delta * delta * float(n1) * float(n2) / float(n)
    return n, mean, m2


def _external_accum_to_dict(accum) -> Dict:
    if not accum:
        return {}
    return {k: dict(v) for k, v in accum.items()}


def _external_accum_from_dict(d: Dict):
    out = defaultdict(_make_external_accum)
    for k, v in (d or {}).items():
        rec = _make_external_accum()
        rec.update(v)
        if "pred_outcome_counts" in v and not isinstance(rec["pred_outcome_counts"], Counter):
            rec["pred_outcome_counts"] = Counter(v["pred_outcome_counts"])
        out[k] = rec
    return out


def _merge_external_accum(dst: Dict, src: Dict) -> None:
    """Merge partial external MC accumulators from disjoint iter shards (same keys, Welford stats)."""
    for key, srec in src.items():
        if key not in dst:
            dst[key] = dict(srec)
            if "pred_outcome_counts" in srec and not isinstance(dst[key]["pred_outcome_counts"], Counter):
                dst[key]["pred_outcome_counts"] = Counter(srec["pred_outcome_counts"])
            continue
        drec = dst[key]
        n1 = int(drec.get("n_iters", 0))
        n2 = int(srec.get("n_iters", 0))
        if not drec.get("dtxsid") and srec.get("dtxsid"):
            drec["dtxsid"] = srec["dtxsid"]
        if not drec.get("preferred_name") and srec.get("preferred_name"):
            drec["preferred_name"] = srec["preferred_name"]
        if not drec.get("smiles") and srec.get("smiles"):
            drec["smiles"] = srec["smiles"]
        if not drec.get("protocol_name") and srec.get("protocol_name"):
            drec["protocol_name"] = srec["protocol_name"]
        if int(drec.get("branch", -1)) < 0 and int(srec.get("branch", -1)) >= 0:
            drec["branch"] = srec["branch"]
        sim_d = drec.get("max_similarity_to_tox21", float("nan"))
        sim_s = srec.get("max_similarity_to_tox21", float("nan"))
        try:
            sim_d_f = float(sim_d)
        except (TypeError, ValueError):
            sim_d_f = float("nan")
        try:
            sim_s_f = float(sim_s)
        except (TypeError, ValueError):
            sim_s_f = float("nan")
        if not math.isfinite(sim_d_f) and math.isfinite(sim_s_f):
            drec["max_similarity_to_tox21"] = sim_s_f
        drec.setdefault("pred_outcome_counts", Counter())
        drec["pred_outcome_counts"] += Counter(srec.get("pred_outcome_counts") or {})
        for prob_key in ("p_ag", "p_ant", "p_mi", "p_nm_active", "p_nm_inactive"):
            _, mean, m2 = _merge_welford_stats(
                n1,
                drec.get(f"{prob_key}_mean", 0.0),
                drec.get(f"{prob_key}_M2", 0.0),
                n2,
                srec.get(f"{prob_key}_mean", 0.0),
                srec.get(f"{prob_key}_M2", 0.0),
            )
            drec[f"{prob_key}_mean"] = mean
            drec[f"{prob_key}_M2"] = m2
        drec["n_iters"] = n1 + n2


def save_branch_mc_shard_state(
    result_dir: Path,
    *,
    mc_iter_start: int,
    mc_iter_end: int,
    n_mc_iterations_config: int,
    seed: int,
    mc_metrics: dict,
    mc_test_split_stats: List[dict],
    accum_mech_test_probs,
    accum_nonmech_test_probs,
    accum_mech_dropped_probs=None,
    accum_nonmech_dropped_probs=None,
    test_pred_accum=None,
    external_accum=None,
    protocol_branch_map=None,
    n_external_chemicals: int = 0,
) -> Path:
    """Persist partial MC accumulators for ``merge_branch_mc_shards.py``."""
    import pickle

    result_dir = Path(result_dir)
    payload = {
        "version": 1,
        "mc_iter_start": int(mc_iter_start),
        "mc_iter_end": int(mc_iter_end),
        "n_mc_iterations_config": int(n_mc_iterations_config),
        "seed": int(seed),
        "mc_metrics": mc_metrics,
        "mc_test_split_stats": list(mc_test_split_stats),
        "accum_mech_test_probs": _branch_prob_accum_to_dict(accum_mech_test_probs),
        "accum_nonmech_test_probs": _branch_prob_accum_to_dict(accum_nonmech_test_probs),
        "accum_mech_dropped_probs": _branch_prob_accum_to_dict(accum_mech_dropped_probs or {}),
        "accum_nonmech_dropped_probs": _branch_prob_accum_to_dict(accum_nonmech_dropped_probs or {}),
        "test_pred_accum": _test_pred_accum_to_dict(test_pred_accum or {}),
        "external_accum": _external_accum_to_dict(external_accum or {}),
        "protocol_branch_map": dict(protocol_branch_map or {}),
        "n_external_chemicals": int(n_external_chemicals),
    }
    path = result_dir / BRANCH_MC_SHARD_STATE_FILENAME
    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    meta = {
        "mc_iter_start": payload["mc_iter_start"],
        "mc_iter_end": payload["mc_iter_end"],
        "n_mc_iterations_config": payload["n_mc_iterations_config"],
        "seed": payload["seed"],
        "state_file": BRANCH_MC_SHARD_STATE_FILENAME,
    }
    with open(result_dir / "branch_mc_shard.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    logging.info(
        "Wrote MC shard state: %s (iters [%s, %s) of %s)",
        path,
        mc_iter_start,
        mc_iter_end,
        n_mc_iterations_config,
    )
    return path


def _merge_prob_accum(dst: Dict, src: Dict, prob_key: str) -> None:
    for key, rec in src.items():
        drec = dst.setdefault(
            key,
            {
                "branch_true": rec.get("branch_true"),
                "outcome_true": rec.get("outcome_true"),
                "cas": rec.get("cas", ""),
                "sample_name": rec.get("sample_name", ""),
            },
        )
        if drec.get("branch_true") is None and rec.get("branch_true") is not None:
            drec["branch_true"] = rec["branch_true"]
        if drec.get("outcome_true") is None and rec.get("outcome_true") is not None:
            drec["outcome_true"] = rec["outcome_true"]
        if not drec.get("cas") and rec.get("cas"):
            drec["cas"] = rec["cas"]
        if not drec.get("sample_name") and rec.get("sample_name"):
            drec["sample_name"] = rec["sample_name"]
        drec.setdefault(prob_key, [])
        drec[prob_key].extend(rec.get(prob_key) or [])


def _merge_test_pred_accum(dst: Dict, src: Dict) -> None:
    for key, rec in src.items():
        drec = dst.setdefault(key, _make_test_pred_accum())
        for field in ("y_true", "ac50_pred", "ac50_obs", "ac50_pred_raw", "branch_is_mech"):
            drec.setdefault(field, [])
            drec[field].extend(rec.get(field) or [])


def merge_branch_mc_shard_states(shard_states: List[dict]) -> dict:
    """Merge shard payloads from :func:`save_branch_mc_shard_state` (sorted by ``mc_iter_start``)."""
    if not shard_states:
        raise ValueError("merge_branch_mc_shard_states: empty shard list")
    shard_states = sorted(shard_states, key=lambda s: int(s["mc_iter_start"]))
    n_cfg = int(shard_states[0]["n_mc_iterations_config"])
    seed = int(shard_states[0]["seed"])
    for s in shard_states[1:]:
        if int(s["n_mc_iterations_config"]) != n_cfg:
            raise ValueError("Shard n_mc_iterations_config mismatch")
        if int(s["seed"]) != seed:
            raise ValueError("Shard SEED mismatch")
    expected = 0
    merged_metrics: dict = {}
    merged_stats: List[dict] = []
    accum_mech: Dict = {}
    accum_nonmech: Dict = {}
    accum_mech_drop: Dict = {}
    accum_nonmech_drop: Dict = {}
    test_pred: Dict = {}
    external_accum: Dict = {}
    protocol_branch_map: Optional[Dict] = None
    n_external_chemicals = 0
    for s in shard_states:
        start, end = int(s["mc_iter_start"]), int(s["mc_iter_end"])
        if start != expected:
            raise ValueError(
                f"Gap or overlap in shard iter ranges: expected start {expected}, got {start}"
            )
        expected = end
        mm = s["mc_metrics"]
        for split in (
            "val",
            "test",
            "excluded",
            "dropped_cc2",
            "test_external_protocol",
            "test_per_protocol",
            "external_lopac",
        ):
            if split not in mm:
                continue
            merged_metrics.setdefault(split, [])
            merged_metrics[split].extend(mm[split])
        if mm.get("external_lopac_ensemble"):
            # Last shard that wrote ensemble wins; recompute after merge below if labels available.
            merged_metrics["external_lopac_ensemble"] = list(mm["external_lopac_ensemble"])
        merged_stats.extend(s.get("mc_test_split_stats") or [])
        _merge_prob_accum(accum_mech, s.get("accum_mech_test_probs") or {}, "p_mech")
        _merge_prob_accum(accum_nonmech, s.get("accum_nonmech_test_probs") or {}, "p_nonmech")
        _merge_prob_accum(accum_mech_drop, s.get("accum_mech_dropped_probs") or {}, "p_mech")
        _merge_prob_accum(accum_nonmech_drop, s.get("accum_nonmech_dropped_probs") or {}, "p_nonmech")
        _merge_test_pred_accum(test_pred, s.get("test_pred_accum") or {})
        src_ext = s.get("external_accum") or {}
        if src_ext:
            if protocol_branch_map is None:
                protocol_branch_map = dict(s.get("protocol_branch_map") or {})
            elif s.get("protocol_branch_map"):
                protocol_branch_map.update(s["protocol_branch_map"])
            n_external_chemicals = max(n_external_chemicals, int(s.get("n_external_chemicals") or 0))
            _merge_external_accum(external_accum, src_ext)
    if expected != n_cfg:
        raise ValueError(
            f"Shards cover iters [0, {expected}) but N_MC_ITERATIONS={n_cfg}; missing shard(s)?"
        )
    return {
        "n_mc_iterations_config": n_cfg,
        "seed": seed,
        "mc_metrics": merged_metrics,
        "mc_test_split_stats": merged_stats,
        "accum_mech_test_probs": accum_mech,
        "accum_nonmech_test_probs": accum_nonmech,
        "accum_mech_dropped_probs": accum_mech_drop,
        "accum_nonmech_dropped_probs": accum_nonmech_drop,
        "test_pred_accum": test_pred,
        "external_accum": external_accum,
        "protocol_branch_map": protocol_branch_map or {},
        "n_external_chemicals": n_external_chemicals,
    }


def load_branch_mc_shard_state(path: Path) -> dict:
    import pickle

    with open(path, "rb") as f:
        state = pickle.load(f)
    if int(state.get("version", 0)) != 1:
        raise ValueError(f"Unsupported shard state version in {path}")
    return state


def write_merged_branch_mc_outputs(merged: dict, result_dir: Path, *, write_ac50: bool = True) -> None:
    """Write combined MC summary / test CSVs from :func:`merge_branch_mc_shard_states` output."""
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    mc_metrics = merged["mc_metrics"]
    write_branch_test_prediction_mc_csvs(
        _branch_prob_accum_from_dict(merged["accum_mech_test_probs"]),
        _branch_nonmech_accum_from_dict(merged["accum_nonmech_test_probs"]),
        result_dir,
    )
    if merged.get("accum_mech_dropped_probs") or merged.get("accum_nonmech_dropped_probs"):
        write_branch_test_prediction_mc_csvs(
            _branch_prob_accum_from_dict(merged.get("accum_mech_dropped_probs") or {}),
            _branch_nonmech_accum_from_dict(merged.get("accum_nonmech_dropped_probs") or {}),
            result_dir,
            mechanism_filename="branch_dropped_cc2_predictions_mechanism_mc_ensemble.csv",
            nonmechanism_filename="branch_dropped_cc2_predictions_nonmechanism_mc_ensemble.csv",
            log_label="dropped_cc2 (whitelist holdout)",
        )
    if merged.get("mc_test_split_stats"):
        split_df = pd.DataFrame(merged["mc_test_split_stats"])
        split_path = result_dir / "branch_mc_test_sets_per_iter.csv"
        split_df.to_csv(split_path, index=False)
        logging.info("Wrote merged test split stats: %s", split_path)
    test_pred_accum = _test_pred_accum_from_dict(merged.get("test_pred_accum") or {})
    if write_ac50 and test_pred_accum:
        save_ac50_correlation_by_chemical_and_protocol(
            test_pred_accum,
            result_dir,
            true_active_only=True,
            min_pairs_group=int(getattr(ProtocolConfig, "BRANCH_AC50_CORR_MIN_PAIRS", 5)),
        )
    ext_accum = merged.get("external_accum") or {}
    ext_accum_obj = _external_accum_from_dict(ext_accum) if ext_accum else {}
    if ext_accum_obj:
        write_external_branch_mc_ensemble_csvs(
            ext_accum_obj,
            merged.get("protocol_branch_map") or {},
            result_dir,
            int(merged["n_mc_iterations_config"]),
            n_external_chemicals=int(merged.get("n_external_chemicals") or 0),
        )
        labels = load_external_branch_labels(ProtocolConfig)
        if labels:
            refresh_external_lopac_ensemble_metrics(
                mc_metrics,
                ext_accum_obj,
                labels,
                _parse_external_eval_thresholds(ProtocolConfig),
            )
    log_and_save_branch_mc_summary(mc_metrics, result_dir)
    logging.info("Merged MC outputs written to %s", result_dir)


def _strip_mc_orchestrator_flags_from_argv(argv: List[str]) -> List[str]:
    """Remove parallel/shard flags so orchestrator can re-invoke the runner on child processes."""
    out: List[str] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok in _MC_ORCHESTRATOR_STRIP_FLAGS:
            if i + 1 < len(argv) and not str(argv[i + 1]).startswith("-"):
                i += 2
            else:
                i += 1
            continue
        if any(tok.startswith(f"{f}=") for f in _MC_ORCHESTRATOR_STRIP_FLAGS):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out


def run_branch_mc_parallel_orchestrator(
    *,
    n_gpus: int,
    output_dir: Path,
    argv: Optional[List[str]] = None,
    gpu_ids: Optional[List[int]] = None,
) -> None:
    """Spawn one subprocess per GPU (MC shard), wait, merge into ``output_dir``."""
    import subprocess

    n_gpus = int(n_gpus)
    if n_gpus < 2:
        raise ValueError(f"--mc-parallel-gpus must be >= 2, got {n_gpus}")
    if gpu_ids is None:
        gpu_ids = list(range(n_gpus))
    if len(gpu_ids) != n_gpus:
        raise ValueError(
            f"--mc-parallel-gpu-ids must list {n_gpus} ids (got {len(gpu_ids)}: {gpu_ids})"
        )
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_root = output_dir / "_mc_shards"
    shard_root.mkdir(parents=True, exist_ok=True)

    script = Path(__file__).resolve()
    base_argv = _strip_mc_orchestrator_flags_from_argv(list(argv or sys.argv[1:]))
    cmd_base = [sys.executable, str(script), *base_argv]

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(output_dir / "mc_parallel_orchestrator.log")],
        force=True,
    )
    logging.info(
        "MC parallel orchestrator: %s GPUs %s → shards under %s, merge → %s",
        n_gpus,
        gpu_ids,
        shard_root,
        output_dir,
    )

    procs = []
    for shard_i, gpu_id in enumerate(gpu_ids):
        shard_dir = shard_root / f"shard{shard_i}"
        shard_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            *cmd_base,
            "--mc-shard-index",
            str(shard_i),
            "--mc-num-shards",
            str(n_gpus),
            "--output-dir",
            str(shard_dir),
        ]
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(int(gpu_id))
        env[BRANCH_MC_SHARD_WORKER_ENV] = "1"
        log_path = shard_dir / "shard.log"
        log_f = open(log_path, "w", encoding="utf-8")
        logging.info("Launch shard %s/%s on GPU %s → %s", shard_i, n_gpus, gpu_id, shard_dir)
        p = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((shard_i, gpu_id, p, log_f, log_path))

    failed = []
    for shard_i, gpu_id, p, log_f, log_path in procs:
        rc = p.wait()
        log_f.close()
        if rc != 0:
            failed.append((shard_i, gpu_id, rc, log_path))
            logging.error("Shard %s (GPU %s) exited %s — see %s", shard_i, gpu_id, rc, log_path)
        else:
            logging.info("Shard %s (GPU %s) finished OK", shard_i, gpu_id)

    if failed:
        raise RuntimeError(
            f"{len(failed)} MC shard(s) failed: "
            + ", ".join(f"shard{s} rc={rc}" for s, _g, rc, _p in failed)
        )

    shard_states = []
    shard_dirs = []
    for shard_i in range(n_gpus):
        shard_dir = shard_root / f"shard{shard_i}"
        shard_dirs.append(shard_dir)
        state_path = shard_dir / BRANCH_MC_SHARD_STATE_FILENAME
        shard_states.append(load_branch_mc_shard_state(state_path))

    merged = merge_branch_mc_shard_states(shard_states)
    write_merged_branch_mc_outputs(merged, output_dir)
    meta = {
        "n_gpus": n_gpus,
        "gpu_ids": gpu_ids,
        "shard_dirs": [str(d) for d in shard_dirs],
        "n_mc_iterations_config": merged["n_mc_iterations_config"],
        "seed": merged["seed"],
    }
    with open(output_dir / "branch_mc_parallel_merge.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    logging.info(
        "Parallel MC complete: merged %s iterations into %s (shard logs under %s)",
        merged["n_mc_iterations_config"],
        output_dir,
        shard_root,
    )


def _parse_cli_scalar(s: str):
    sl = s.strip().strip('"').strip("'")
    if sl.lower() in ("true", "false"):
        return sl.lower() == "true"
    try:
        return int(sl)
    except ValueError:
        pass
    try:
        return float(sl)
    except ValueError:
        return sl


def _apply_protocol_config_overrides(pairs: List[str]) -> None:
    """Apply KEY=VALUE pairs to existing ProtocolConfig attributes."""
    for pair in pairs:
        if "=" not in pair:
            raise ValueError(f"Expected KEY=VALUE, got {pair!r}")
        key, _, rest = pair.partition("=")
        key = key.strip()
        if not key:
            raise ValueError(f"Empty key in {pair!r}")
        if key == "COMBINED_DATA_PATH":
            raise ValueError(
                "COMBINED_DATA_PATH is fixed in config.py (COMBINED_DATA_PATH_FIXED); it cannot be overridden via --set."
            )
        if key in ("BRANCH_USE_TEXT_TEACHER", "PHASE1_CHEM_PROTOCOL_TEACHER"):
            warnings.warn(
                f"--set {key} is deprecated; use PHASE1_CHEM_BIOLINK_TEACHER.",
                DeprecationWarning,
                stacklevel=2,
            )
            key = "PHASE1_CHEM_BIOLINK_TEACHER"
        invert_phase1_distill = False
        if key == "BRANCH_CHEM_TEXT_DISTILL_TEACHER":
            warnings.warn(
                "--set BRANCH_CHEM_TEXT_DISTILL_TEACHER is deprecated; use PHASE1_DISTILLATION "
                "or --phase1-distill-on / --phase1-distill-off.",
                DeprecationWarning,
                stacklevel=2,
            )
            key = "PHASE1_DISTILLATION"
        if key == "BRANCH_SKIP_PHASE1_DISTILL":
            warnings.warn(
                "--set BRANCH_SKIP_PHASE1_DISTILL is deprecated; use PHASE1_DISTILLATION "
                "or --phase1-distill-on / --phase1-distill-off.",
                DeprecationWarning,
                stacklevel=2,
            )
            key = "PHASE1_DISTILLATION"
            invert_phase1_distill = True
        if not hasattr(ProtocolConfig, key):
            raise ValueError(f"ProtocolConfig has no attribute {key!r}")
        val = _parse_cli_scalar(rest)
        if invert_phase1_distill:
            val = not bool(val)
        if key == "ASSAY_BACKBONE_DIR":
            apply_runtime_data_paths(assay_backbone_dir=Path(str(val)).expanduser().resolve())
            continue
        if key == "ASSAY_EMBEDDINGS_DIR":
            apply_runtime_data_paths(assay_embeddings_dir=Path(str(val)).expanduser().resolve())
            continue
        if key.endswith("_DIR") or key.endswith("_PATH") or key in (
            "RESULT_DIR",
            "DATA_DIR",
            "TEACHER_RESULT_BASE",
        ):
            val = Path(str(val)).expanduser().resolve()
        setattr(ProtocolConfig, key, val)
        if key == "PHASE1_CHEM_BIOLINK_TEACHER":
            ProtocolConfig.PHASE1_CHEM_PROTOCOL_TEACHER = ProtocolConfig.PHASE1_CHEM_BIOLINK_TEACHER
            ProtocolConfig.BRANCH_USE_TEXT_TEACHER = ProtocolConfig.PHASE1_CHEM_BIOLINK_TEACHER
    refresh_path_module_aliases()


def _effective_config_pairs_for_cli(
    pairs: Optional[List[str]],
    *,
    output_dir: Optional[str],
) -> Tuple[Optional[List[str]], bool]:
    """If ``output_dir`` is set, drop ``RESULT_DIR`` from ``--set`` so the CLI output directory always wins."""
    if not pairs:
        return None, False
    if output_dir is None:
        return list(pairs), False
    kept: List[str] = []
    dropped_result_dir = False
    for p in pairs:
        if "=" in p and p.split("=", 1)[0].strip() == "RESULT_DIR":
            dropped_result_dir = True
            continue
        kept.append(p)
    return (kept if kept else None), dropped_result_dir


# External eval is toggled only by ``--evaluate-external-chemical``, not ProtocolConfig / --set.
_BRANCH_CLI_RESERVED_OVERRIDE_KEYS = frozenset({"BRANCH_ENABLE_EXTERNAL"})


def _strip_branch_reserved_cli_overrides(pairs: Optional[List[str]]) -> Tuple[Optional[List[str]], List[str]]:
    """Drop ``--set`` keys that are reserved for dedicated CLI flags. Returns ``(filtered_pairs, dropped_key_names)``."""
    if not pairs:
        return None, []
    kept: List[str] = []
    dropped: List[str] = []
    for p in pairs:
        if "=" not in p:
            kept.append(p)
            continue
        key = p.split("=", 1)[0].strip()
        if key in _BRANCH_CLI_RESERVED_OVERRIDE_KEYS:
            dropped.append(key)
            continue
        kept.append(p)
    return (kept if kept else None), dropped


def _sync_cc2_whitelist_with_protocol_config() -> None:
    """Apply ``ProtocolConfig.USE_CC2`` to ``model`` and ``mc`` (Curve_class2 whitelist + branch CC2 sets)."""
    import model as _assay_m
    # QC magnitude filter uses model.Config.ALLOW_CC2_MAGNITUDE_5; keep it aligned with the mech-agg knob
    # so CC2=±5 (e.g. 17α-estradiol) is not dropped before branch-aware aggregation.
    allow5 = bool(getattr(ProtocolConfig, "ALLOW_CC2_MAGNITUDE_5_IN_MECH_AGG", False))
    _assay_m.Config.ALLOW_CC2_MAGNITUDE_5 = allow5
    _assay_m.sync_cc2_whitelist_with_protocol_config(mc)
    mc.sync_branch_cc2_label_constants(_assay_m.ALLOWED_CURVE_CLASS2_FOR_AGG)
    logging.info(
        "CC2 sync: USE_CC2=%s ALLOW_CC2_MAGNITUDE_5=%s CC2_MECH_ACTIVE=%s "
        "(branch agg / QC; mech labels = author Assay_outcome × Mode-masked CC2; no unknown-outcome imputation)",
        getattr(ProtocolConfig, "USE_CC2", None),
        allow5,
        sorted(mc.CC2_MECH_ACTIVE),
    )


def _collect_z_and_z_mech(
    model: "BranchMeanPoolStudent",
    data_loader: DataLoader,
    cfg,
    h_chem_cache,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (z_student, z_mech, branch_is_mech, mech3_label, nonmech2_label) as numpy arrays."""
    device = cfg.DEVICE
    model.eval()
    zs, zm, br, m3, n2 = [], [], [], [], []
    use_cache = h_chem_cache is not None and _branch_can_reuse_frozen_chem_cache(cfg)
    cache = h_chem_cache if use_cache else None
    with torch.no_grad():
        for batch in data_loader:
            smiles = batch["smiles"]
            protocol_idx = batch["protocol_indices"].to(device)
            assay_meta = _batch_assay_meta_to_device(batch, device)
            tox_vec = _batch_toxprint_to_device(batch, device)
            autocast_ctx = get_autocast() if cfg.USE_AMP else get_autocast_disabled()
            with autocast_ctx:
                if getattr(model, "structure_mode", None) == "chem_text":
                    fk = _branch_student_forward_kwargs(batch, device)
                    z = model.encode_z(
                        smiles,
                        h_chem_cache=cache,
                        **fk,
                    )
                elif cache is not None and getattr(model, "structure_mode", None) != "toxprint":
                    _, _, h_chem_batch = mc.get_batch_embeddings_from_cache(
                        h_chem_cache, smiles, protocol_idx.device
                    )
                    z = model.encode_cls_from_chem(
                        h_chem_batch, protocol_idx, assay_meta_idxs=assay_meta, toxprint_vec=tox_vec
                    )
                elif cache is not None:
                    z = model.encode_cls_toxprint_only(
                        protocol_idx, assay_meta_idxs=assay_meta, toxprint_vec=tox_vec
                    )
                else:
                    tid = batch.get("input_ids")
                    am = batch.get("attention_mask")
                    if tid is not None and am is not None:
                        tid = tid.to(device)
                        am = am.to(device)
                        z = model.encode_cls_from_tokens(
                            tid, am, protocol_idx, assay_meta_idxs=assay_meta, toxprint_vec=tox_vec
                        )
                    else:
                        z = model.encode_cls(
                            smiles, protocol_idx, assay_meta_idxs=assay_meta, toxprint_vec=tox_vec
                        )
                z_m = model.mech_projector(z)
            zs.append(z.float().cpu().numpy())
            zm.append(z_m.float().cpu().numpy())
            br.append(batch["branch_is_mech"].numpy())
            m3.append(batch["mech3_label"].numpy())
            n2.append(batch["nonmech2_label"].numpy())
    return (
        np.concatenate(zs, axis=0),
        np.concatenate(zm, axis=0),
        np.concatenate(br, axis=0).ravel(),
        np.concatenate(m3, axis=0).ravel(),
        np.concatenate(n2, axis=0).ravel(),
    )


def _empty_embedding_pack(dim_z: int) -> Tuple[np.ndarray, ...]:
    z = np.zeros((0, dim_z), dtype=np.float32)
    e = np.array([], dtype=np.int64)
    return z, z, e, e, e


def _collect_embeddings_for_df(
    model: "BranchMeanPoolStudent",
    df: pd.DataFrame,
    teacher_cls_df: pd.DataFrame,
    protocol_to_idx: Dict[str, int],
    assay_metadata_vocabs,
    cfg,
    h_chem_cache,
    *,
    dim_z: Optional[int] = None,
    toxprint_by_smiles: Optional[Dict[str, np.ndarray]] = None,
    toxprint_dim: int = 729,
    toxprint_key_col: str = "SMILES",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Embed all rows of ``df``; if empty, return zero-row arrays (needs ``dim_z`` when empty)."""
    if len(df) == 0:
        if dim_z is None:
            raise ValueError("dim_z required for empty dataframe")
        return _empty_embedding_pack(dim_z)
    ds = BranchProtocolDataset(
        df,
        teacher_cls_df,
        protocol_to_idx,
        metadata_vocabs=assay_metadata_vocabs,
        toxprint_by_smiles=toxprint_by_smiles,
        toxprint_dim=toxprint_dim,
        toxprint_key_col=toxprint_key_col,
    )
    loader = DataLoader(
        ds,
        batch_size=min(int(getattr(cfg, "BATCH_SIZE", 4096)), 2048),
        shuffle=False,
        collate_fn=collate_branch,
        **_branch_dl_kwargs(cfg, train=False),
    )
    return _collect_z_and_z_mech(model, loader, cfg, h_chem_cache)


def _stratified_subsample(
    X: np.ndarray,
    y: np.ndarray,
    max_n: int,
    random_state: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    if X.shape[0] <= max_n:
        return X, y
    frac = max_n / float(X.shape[0])
    Xs, _, ys, _ = train_test_split(
        X, y, train_size=frac, stratify=y, random_state=random_state
    )
    return Xs, ys


def _stratified_subsample_indices(
    y: np.ndarray,
    max_n: int,
    random_state: int = 0,
) -> np.ndarray:
    """Row indices for a stratified subsample of size ``min(max_n, len(y))``, matching ``_stratified_subsample``."""
    y = np.asarray(y).ravel()
    n = y.shape[0]
    if n <= max_n:
        return np.arange(n, dtype=np.int64)
    frac = max_n / float(n)
    idx = np.arange(n, dtype=np.int64)
    tr, _ = train_test_split(idx, train_size=frac, stratify=y, random_state=random_state)
    return np.asarray(tr, dtype=np.int64)


def _linear_probe_fit_train_eval_val_test(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    *,
    three_class: bool,
) -> Dict[str, object]:
    """Fit logistic regression on train rows only; report accuracy / macro-F1 on val and test.

    Uses ``solver='lbfgs'`` only (multinomial multiclass is the lbfgs default). Do not pass
    ``multi_class=`` — removed in scikit-learn ≥1.8 / deprecated in 1.7.
    """
    y_train = np.asarray(y_train, dtype=np.int64).ravel()
    y_val = np.asarray(y_val, dtype=np.int64).ravel()
    y_test = np.asarray(y_test, dtype=np.int64).ravel()
    label_set = np.array([0, 1, 2], dtype=np.int64) if three_class else np.array([0, 1], dtype=np.int64)

    out: Dict[str, object] = {
        "n_fit_train": float(len(y_train)),
        "val": {"accuracy": float("nan"), "macro_f1": float("nan"), "n": float(len(y_val))},
        "test": {"accuracy": float("nan"), "macro_f1": float("nan"), "n": float(len(y_test))},
    }
    if X_train.shape[0] < 4 or np.unique(y_train).size < 2:
        return out

    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs",
    )
    clf.fit(X_train, y_train)

    def _eval_block(X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        if X.shape[0] == 0:
            return {"accuracy": float("nan"), "macro_f1": float("nan"), "n": 0.0}
        pred = clf.predict(X)
        acc = float(accuracy_score(y, pred))
        macro = float(f1_score(y, pred, average="macro", labels=label_set, zero_division=0))
        return {"accuracy": acc, "macro_f1": macro, "n": float(len(y))}

    out["val"] = _eval_block(X_val, y_val)
    out["test"] = _eval_block(X_test, y_test)
    return out


def _fit_2d(X: np.ndarray, method: str, random_state: int) -> np.ndarray:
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
    raise ValueError(method)


def _scatter_2d(
    coords: np.ndarray,
    y: np.ndarray,
    class_names: List[str],
    title: str,
    path: Path,
    *,
    embedding_method: str = "umap",
) -> None:
    y = np.asarray(y, dtype=np.int64).ravel()
    ml = embedding_method.strip().lower()
    uniq = sorted(int(u) for u in np.unique(y))
    fig, ax = plt.subplots(figsize=(7, 6))
    for j, c in enumerate(uniq):
        m = y == c
        label = class_names[c] if 0 <= c < len(class_names) else str(c)
        ax.scatter(coords[m, 0], coords[m, 1], s=6, alpha=0.75, label=label, color=f"C{j % 10}")
    ax.set_title(title)
    if ml == "tsne":
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
    else:
        ax.set_xlabel("dim-1")
        ax.set_ylabel("dim-2")
    ax.legend(markerscale=2, fontsize=8, loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _run_embedding_quality_pipeline(
    student: "BranchMeanPoolStudent",
    balanced_train_df_curve: pd.DataFrame,
    balanced_val_df_curve: pd.DataFrame,
    balanced_test_df_curve: pd.DataFrame,
    teacher_cls_df: pd.DataFrame,
    protocol_to_idx: Dict[str, int],
    assay_metadata_vocabs,
    cfg,
    h_chem_cache,
    *,
    viz_split: str,
    embedding_output_dir: Optional[str],
    max_viz: int,
    embedding_methods: Tuple[str, ...],
    mc_iter_for_split: int,
    seed_split: int,
    weights_label: str,
    toxprint_by_smiles: Optional[Dict[str, np.ndarray]] = None,
    toxprint_dim: int = 729,
    toxprint_key_col: str = "SMILES",
) -> None:
    """Collect z_student / z_mech on train·val·test, linear probes (fit train → val/test), UMAP/t-SNE on ``viz_split``."""
    z_s_tr, z_m_tr, br_tr, m3_tr, n2_tr = _collect_embeddings_for_df(
        student,
        balanced_train_df_curve,
        teacher_cls_df,
        protocol_to_idx,
        assay_metadata_vocabs,
        cfg,
        h_chem_cache,
        dim_z=None,
        toxprint_by_smiles=toxprint_by_smiles,
        toxprint_dim=toxprint_dim,
        toxprint_key_col=toxprint_key_col,
    )
    dim_z = int(z_s_tr.shape[1])
    z_s_va, z_m_va, br_va, m3_va, n2_va = _collect_embeddings_for_df(
        student,
        balanced_val_df_curve,
        teacher_cls_df,
        protocol_to_idx,
        assay_metadata_vocabs,
        cfg,
        h_chem_cache,
        dim_z=dim_z,
        toxprint_by_smiles=toxprint_by_smiles,
        toxprint_dim=toxprint_dim,
        toxprint_key_col=toxprint_key_col,
    )
    z_s_te, z_m_te, br_te, m3_te, n2_te = _collect_embeddings_for_df(
        student,
        balanced_test_df_curve,
        teacher_cls_df,
        protocol_to_idx,
        assay_metadata_vocabs,
        cfg,
        h_chem_cache,
        dim_z=dim_z,
        toxprint_by_smiles=toxprint_by_smiles,
        toxprint_dim=toxprint_dim,
        toxprint_key_col=toxprint_key_col,
    )
    logging.info(
        "Collected embeddings: train=%s val=%s test=%s dim_z=%s",
        z_s_tr.shape[0],
        z_s_va.shape[0],
        z_s_te.shape[0],
        dim_z,
    )

    out_root = Path(embedding_output_dir).expanduser().resolve() if embedding_output_dir else (cfg.RESULT_DIR / "embedding_quality")
    out_root.mkdir(parents=True, exist_ok=True)

    results: Dict[str, object] = {
        "linear_probe": "fit_train_eval_val_test",
        "viz_split": viz_split,
        "mc_iter_for_split": mc_iter_for_split,
        "seed_split": seed_split,
        "weights_source": weights_label,
        "n_rows_train": int(z_s_tr.shape[0]),
        "n_rows_val": int(z_s_va.shape[0]),
        "n_rows_test": int(z_s_te.shape[0]),
    }

    mt_tr = (br_tr == 1) & (m3_tr >= 0) & (m3_tr <= 2)
    mt_va = (br_va == 1) & (m3_va >= 0) & (m3_va <= 2)
    mt_te = (br_te == 1) & (m3_te >= 0) & (m3_te <= 2)
    if int(mt_tr.sum()) >= 4 and np.unique(m3_tr[mt_tr]).size >= 2:
        rs = _linear_probe_fit_train_eval_val_test(
            z_s_tr[mt_tr],
            m3_tr[mt_tr],
            z_s_va[mt_va],
            m3_va[mt_va],
            z_s_te[mt_te],
            m3_te[mt_te],
            three_class=True,
        )
        rm = _linear_probe_fit_train_eval_val_test(
            z_m_tr[mt_tr],
            m3_tr[mt_tr],
            z_m_va[mt_va],
            m3_va[mt_va],
            z_m_te[mt_te],
            m3_te[mt_te],
            three_class=True,
        )
        results["mech_linear_probe_z_student"] = rs
        results["mech_linear_probe_z_mech"] = rm
        logging.info("Mechanism linear probe (3-class, fit train): z_student %s | z_mech %s", rs, rm)
    else:
        logging.warning(
            "Too few mechanism supervised train rows (%s) or <2 classes; skipping mech linear probes.",
            int(mt_tr.sum()),
        )

    nm_tr = (br_tr == 0) & (n2_tr >= 0) & (n2_tr <= 1)
    nm_va = (br_va == 0) & (n2_va >= 0) & (n2_va <= 1)
    nm_te = (br_te == 0) & (n2_te >= 0) & (n2_te <= 1)
    if int(nm_tr.sum()) >= 4 and np.unique(n2_tr[nm_tr]).size >= 2:
        rn = _linear_probe_fit_train_eval_val_test(
            z_s_tr[nm_tr],
            n2_tr[nm_tr],
            z_s_va[nm_va],
            n2_va[nm_va],
            z_s_te[nm_te],
            n2_te[nm_te],
            three_class=False,
        )
        results["nonmech_linear_probe_z_student"] = rn
        logging.info("Non-mech linear probe (binary, fit train): z_student %s", rn)
    else:
        logging.warning(
            "Too few non-mech supervised train rows (%s) or <2 classes; skipping non-mech linear probe.",
            int(nm_tr.sum()),
        )

    viz_map = {
        "train": (z_s_tr, z_m_tr, br_tr, m3_tr, n2_tr),
        "val": (z_s_va, z_m_va, br_va, m3_va, n2_va),
        "test": (z_s_te, z_m_te, br_te, m3_te, n2_te),
    }
    z_s, z_m, br, m3, n2 = viz_map[viz_split]
    if z_s.shape[0] == 0:
        logging.warning("Viz split %r is empty; skipping UMAP/t-SNE plots.", viz_split)
    else:
        mech_ok = (br == 1) & (m3 >= 0) & (m3 <= 2)
        if mech_ok.sum() >= 3:
            Xs = z_s[mech_ok]
            Xm = z_m[mech_ok]
            ym = m3[mech_ok].astype(np.int64)
            sub_i = _stratified_subsample_indices(ym, max_viz, random_state=0)
            Xs_v, Xm_v, ys_v = Xs[sub_i], Xm[sub_i], ym[sub_i]
            names_mech = list(MECH3_CLASS_NAMES)
            for meth in embedding_methods:
                if meth == "umap" and umap is None:
                    logging.warning("Skipping UMAP (umap-learn not installed).")
                    continue
                try:
                    coords_s = _fit_2d(Xs_v, meth, random_state=1)
                    _scatter_2d(
                        coords_s,
                        ys_v,
                        names_mech,
                        f"Mechanism ({viz_split}) — z_student ({meth.upper()})",
                        out_root / f"mech_z_student_{meth}.png",
                        embedding_method=meth,
                    )
                    coords_m = _fit_2d(Xm_v, meth, random_state=1)
                    _scatter_2d(
                        coords_m,
                        ys_v,
                        names_mech,
                        f"Mechanism ({viz_split}) — z_mech ({meth.upper()})",
                        out_root / f"mech_z_mech_{meth}.png",
                        embedding_method=meth,
                    )
                except Exception as ex:
                    logging.warning("Mechanism %s plot failed: %s", meth, ex)
        else:
            logging.warning(
                "Too few mechanism supervised rows on viz split %r (%s); skipping mech plots.",
                viz_split,
                int(mech_ok.sum()),
            )

        nm_ok = (br == 0) & (n2 >= 0) & (n2 <= 1)
        if nm_ok.sum() >= 3:
            Xn = z_s[nm_ok]
            yn = n2[nm_ok].astype(np.int64)
            Xn_v, yn_v = _stratified_subsample(Xn, yn, max_viz, random_state=1)
            names_nm = ["active", "inactive"]
            for meth in embedding_methods:
                if meth == "umap" and umap is None:
                    continue
                try:
                    coords = _fit_2d(Xn_v, meth, random_state=2)
                    _scatter_2d(
                        coords,
                        yn_v,
                        names_nm,
                        f"Non-mech ({viz_split}) — z_student ({meth.upper()})",
                        out_root / f"nonmech_z_student_{meth}.png",
                        embedding_method=meth,
                    )
                except Exception as ex:
                    logging.warning("Non-mech %s plot failed: %s", meth, ex)
        else:
            logging.warning(
                "Too few non-mech supervised rows on viz split %r (%s); skipping non-mech plots.",
                viz_split,
                int(nm_ok.sum()),
            )

    summary_path = out_root / "embedding_probe_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logging.info("Wrote %s", summary_path)
    logging.info("Embedding analysis done. Plots under %s", out_root)


def main_embedding_analysis(
    *,
    checkpoint: str,
    viz_split: str,
    mc_iter_for_split: int,
    teacher_type: Optional[str],
    output_dir: Optional[str],
    config_overrides: Optional[List[str]],
    embedding_output_dir: Optional[str],
    max_viz: int,
    embedding_methods: Tuple[str, ...] = ("umap", "tsne"),
    teacher_result_base: Optional[str] = None,
    assay_backbone_dir: Optional[str] = None,
    assay_embeddings_dir: Optional[str] = None,
    cc2_use: Optional[str] = None,
    branch_structure_mode: Optional[str] = None,
    feature_fusion: Optional[str] = None,
    use_random_chemberta: Optional[bool] = None,
) -> None:
    """UMAP/t-SNE on one split + linear probes fit on **train** embeddings, evaluated on **val** and **test**."""
    apply_runtime_data_paths(
        teacher_result_base=teacher_result_base,
        assay_backbone_dir=assay_backbone_dir,
        assay_embeddings_dir=assay_embeddings_dir,
    )
    if teacher_type is not None:
        apply_teacher_type(teacher_type)
    pairs_effective, dropped_result_dir_override = _effective_config_pairs_for_cli(
        config_overrides, output_dir=output_dir
    )
    pairs_effective, dropped_reserved_cli = _strip_branch_reserved_cli_overrides(pairs_effective)
    result_dir_in_overrides = False
    if pairs_effective:
        result_dir_in_overrides = any(
            p.split("=", 1)[0].strip() == "RESULT_DIR" for p in pairs_effective if "=" in p
        )
        _apply_protocol_config_overrides(pairs_effective)

    if cc2_use is not None:
        ProtocolConfig.USE_CC2 = cc2_use
    _sync_cc2_whitelist_with_protocol_config()

    if branch_structure_mode is not None:
        ProtocolConfig.BRANCH_STRUCTURE_MODE = branch_structure_mode
    if feature_fusion is not None:
        ProtocolConfig.BRANCH_FEATURE_FUSION = _normalize_branch_feature_fusion(feature_fusion)
    if use_random_chemberta is True:
        ProtocolConfig.USE_RANDOM_CHEMBERTA = True

    if os.environ.get("LOCAL_RANK") is not None and int(os.environ["LOCAL_RANK"]) != 0:
        return
    ProtocolConfig.DDP = False
    ProtocolConfig.WORLD_SIZE = 1
    ProtocolConfig.LOCAL_RANK = 0
    if torch.cuda.is_available():
        gpu_id = getattr(ProtocolConfig, "GPU_ID", None)
        if gpu_id is None:
            gpu_id = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(int(gpu_id))
        ProtocolConfig.DEVICE = torch.device(f"cuda:{int(gpu_id)}")

    base_dir = ProtocolConfig.RESULT_DIR
    if output_dir is not None:
        ProtocolConfig.RESULT_DIR = Path(output_dir).expanduser().resolve()
    elif not result_dir_in_overrides:
        ProtocolConfig.RESULT_DIR = base_dir.parent / f"{base_dir.name}_branch"
    ProtocolConfig.RESULT_DIR.mkdir(parents=True, exist_ok=True)
    tmpdir = _configure_tmpdir(ProtocolConfig)

    set_seed(
        ProtocolConfig.SEED,
        deterministic_cuda=getattr(ProtocolConfig, "DETERMINISTIC_CUDA", True),
    )
    log_path = ProtocolConfig.RESULT_DIR / "embedding_analysis.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path)],
        force=True,
    )
    for _k in dropped_reserved_cli:
        logging.warning(
            "Ignoring --set %s=... (reserved: external chemical eval is only for the branch training runner via "
            "--evaluate-external-chemical).",
            _k,
        )
    if dropped_result_dir_override:
        logging.warning(
            "--output-dir is set: ignoring --set RESULT_DIR (RESULT_DIR=%s)",
            ProtocolConfig.RESULT_DIR,
        )
    logging.info("Embedding quality analysis (UMAP/t-SNE + linear probes)")
    logging.info(
        "Multiprocessing: file storage=%s (TMPDIR=%s)",
        tmpdir,
        os.environ.get("TMPDIR"),
    )
    log_core_knobs(ProtocolConfig)

    teacher_cls_df = mc.load_protocol_cls_teacher()
    train_df, val_df, test_df, full_df, dropped_cc2_curve_df = mc.load_and_prepare_data(teacher_cls_df)
    train_df_curve = mc.aggregate_curves_allowed_cc2(train_df)
    val_df_curve = mc.aggregate_curves_allowed_cc2(val_df)
    test_df_curve = mc.aggregate_curves_allowed_cc2(test_df)
    train_df_curve = mc.prepare_flat_outcome_labels(train_df_curve)
    val_df_curve = mc.prepare_flat_outcome_labels(val_df_curve)
    test_df_curve = mc.prepare_flat_outcome_labels(test_df_curve)

    protocol_names = sorted(teacher_cls_df["Protocol_name"].unique())
    protocol_to_idx = {name: i for i, name in enumerate(protocol_names)}

    full_pool_df = pd.concat([train_df_curve, val_df_curve, test_df_curve], ignore_index=True)
    nd = full_pool_df.duplicated(subset=["SMILES", "Protocol_name"]).sum()
    if nd:
        full_pool_df = full_pool_df.drop_duplicates(subset=["SMILES", "Protocol_name"], keep="first")
    full_pool_df = add_branch_labels(full_pool_df)
    mc.log_mech_unknown_outcome_cc2_recovery(full_pool_df)

    use_meta_emb = bool(getattr(ProtocolConfig, "BRANCH_USE_ASSAY_METADATA_EMB", False))
    assay_metadata_vocabs = None
    if use_meta_emb:
        assay_metadata_vocabs = build_assay_metadata_vocabs(full_pool_df)
        assay_metadata_vocab_sizes = {k: len(v) for k, v in assay_metadata_vocabs.items()}
    else:
        assay_metadata_vocab_sizes = None

    toxprint_by_smiles, toxprint_dim, toxprint_key_col = _branch_toxprint_from_cfg(ProtocolConfig)
    structure_mode_eff = _branch_structure_mode(ProtocolConfig, toxprint_by_smiles is not None)
    morgan_n_bits = int(getattr(ProtocolConfig, "BRANCH_MORGAN_N_BITS", 2048))
    global _ACTIVE_BRANCH_FP_RESOLVER
    _ACTIVE_BRANCH_FP_RESOLVER = build_branch_fingerprint_resolver(
        ProtocolConfig,
        toxprint_by_smiles,
        need_toxprint=structure_mode_needs_toxprint(structure_mode_eff),
        need_morgan=structure_mode_needs_morgan(structure_mode_eff),
        toxprint_generate_on_miss=_branch_toxprint_generate_on_miss(ProtocolConfig, structure_mode_eff),
    )
    _warn_branch_toxprint_lookup_empty(toxprint_by_smiles, structure_mode_eff)
    _warn_branch_toxprint_train_coverage(
        toxprint_by_smiles, full_pool_df, ProtocolConfig, structure_mode_eff
    )

    seed_split = int(ProtocolConfig.SEED) + int(mc_iter_for_split)
    balanced_train_df_curve, balanced_val_df_curve, balanced_test_df_curve = mc.mc_balanced_pool_then_split_smiles(
        full_pool_df,
        seed_split,
        ProtocolConfig.INACTIVE_RATIO,
        **_mc_balance_kwargs_from_cfg(ProtocolConfig),
    )
    if len(balanced_train_df_curve) == 0:
        logging.error("MC-balanced train split is empty; aborting embedding analysis.")
        return

    use_random_chemberta = getattr(ProtocolConfig, "USE_RANDOM_CHEMBERTA", False)
    use_cache = not use_random_chemberta and (
        bool(getattr(ProtocolConfig, "FREEZE_CHEMBERTA_DISTILL", False))
        or bool(getattr(ProtocolConfig, "FREEZE_CHEMBERTA_OUTCOME", False))
        or _branch_phase2_chemberta_frozen_all(ProtocolConfig)
    )
    h_chem_cache = None
    if use_cache:
        shared_tokenizer, shared_chemberta = load_chemberta_pair(ProtocolConfig.CHEM_MODEL_NAME)
        u = (
            set(train_df_curve["SMILES"].astype(str).str.strip())
            | set(val_df_curve["SMILES"].astype(str).str.strip())
            | set(test_df_curve["SMILES"].astype(str).str.strip())
        )
        h_chem_cache = mc.compute_chem_embedding_cache(
            shared_chemberta,
            shared_tokenizer,
            list(u),
            ProtocolConfig.DEVICE,
            store=getattr(ProtocolConfig, "CHEMBERTA_EMBEDDING_CACHE", "tokens"),
        )
        del shared_chemberta, shared_tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    chem_dim = from_pretrained_local(
        AutoConfig.from_pretrained, ProtocolConfig.CHEM_MODEL_NAME
    ).hidden_size
    dr_dim = None
    num_dr_tokens = 15
    _cls_d = int(getattr(ProtocolConfig, "CLS_DIM", 768))
    if "dr_tokens" in teacher_cls_df.columns:
        arr = np.asarray(teacher_cls_df["dr_tokens"].iloc[0])
        if arr.ndim >= 2:
            dr_dim = int(arr.shape[-1])
            num_dr_tokens = int(arr.shape[0])
        else:
            flat = int(arr.size)
            if flat % _cls_d == 0 and flat >= _cls_d:
                dr_dim = _cls_d
                num_dr_tokens = flat // _cls_d
            else:
                dr_dim = flat
                num_dr_tokens = _infer_num_dr_tokens(teacher_cls_df["dr_tokens"].iloc[0], dr_dim)

    use_cls_concat = getattr(ProtocolConfig, "TEACHER_TYPE", "bi") == "cls"
    feature_fusion = _normalize_branch_feature_fusion(
        getattr(ProtocolConfig, "BRANCH_FEATURE_FUSION", "concat")
    )
    logging.info("BranchMeanPoolStudent feature_fusion=%s structure_mode=%s", feature_fusion, structure_mode_eff)
    student = BranchMeanPoolStudent(
        chem_model_name=ProtocolConfig.CHEM_MODEL_NAME,
        num_protocols=len(protocol_names),
        cls_dim=ProtocolConfig.CLS_DIM,
        hidden_dim=ProtocolConfig.HIDDEN_DIM,
        dropout=ProtocolConfig.DROPOUT,
        num_dr_tokens=num_dr_tokens,
        dr_token_dim=dr_dim,
        freeze_chemberta=ProtocolConfig.FREEZE_CHEMBERTA_DISTILL,
        unfreeze_top_n=getattr(ProtocolConfig, "CHEMBERTA_UNFREEZE_TOP_N", 0),
        use_cls_concat_teacher=use_cls_concat,
        assay_metadata_vocab_sizes=assay_metadata_vocab_sizes if use_meta_emb else None,
        structure_mode=structure_mode_eff,
        toxprint_dim=toxprint_dim,
        morgan_n_bits=morgan_n_bits,
        feature_fusion=feature_fusion,
    ).to(ProtocolConfig.DEVICE)

    ckpt_path = Path(checkpoint).expanduser().resolve()
    state = torch.load(ckpt_path, map_location=ProtocolConfig.DEVICE)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    missing, unexpected = student.load_state_dict(state, strict=False)
    if missing:
        logging.warning("Checkpoint missing keys (first 12): %s", missing[:12])
    if unexpected:
        logging.warning("Checkpoint unexpected keys (first 12): %s", unexpected[:12])

    _run_embedding_quality_pipeline(
        student,
        balanced_train_df_curve,
        balanced_val_df_curve,
        balanced_test_df_curve,
        teacher_cls_df,
        protocol_to_idx,
        assay_metadata_vocabs,
        ProtocolConfig,
        h_chem_cache,
        viz_split=viz_split,
        embedding_output_dir=embedding_output_dir,
        max_viz=max_viz,
        embedding_methods=embedding_methods,
        mc_iter_for_split=mc_iter_for_split,
        seed_split=seed_split,
        weights_label=str(ckpt_path),
        toxprint_by_smiles=toxprint_by_smiles,
        toxprint_dim=toxprint_dim,
        toxprint_key_col=toxprint_key_col,
    )


def main(
    teacher_type=None,
    output_dir=None,
    config_overrides=None,
    embedding_after_mc: bool = False,
    teacher_result_base=None,
    assay_backbone_dir=None,
    assay_embeddings_dir=None,
    cc2_use=None,
    branch_structure_mode=None,
    feature_fusion=None,
    phase1_cls_fusion=None,
    use_random_chemberta=None,
    evaluate_external_chemical=None,
    mse_alpha=None,
    branch_phase2_early_stop_metric=None,
    phase1_teacher_mech_ag_ant_f1_min=None,
    phase1_teacher_freeze_min_epochs=None,
    phase1_fixed_teacher_epochs=None,
    phase1_co_adapt_teacher=None,
    branch_curve_distill=None,
    branch_curve_tok_distill_weight=None,
    phase1_chem_biolink_teacher=None,
    branch_text_teacher_weight=None,
    branch_text_teacher_tokens_path=None,
    phase1_distillation=None,
    bi_teacher_cache_path=None,
    text_teacher_cache_path=None,
    bi_teacher_weights_path=None,
    text_teacher_weights_path=None,
    mc_iter_start: Optional[int] = None,
    mc_iter_end: Optional[int] = None,
    mc_shard_index: Optional[int] = None,
    mc_num_shards: Optional[int] = None,
    single_protocol: Optional[str] = None,
    union_protocols: Optional[str] = None,
    external_protocol: Optional[str] = None,
):
    apply_runtime_data_paths(
        teacher_result_base=teacher_result_base,
        assay_backbone_dir=assay_backbone_dir,
        assay_embeddings_dir=assay_embeddings_dir,
    )
    if teacher_type is not None:
        apply_teacher_type(teacher_type)

    pairs_effective, dropped_result_dir_override = _effective_config_pairs_for_cli(
        config_overrides, output_dir=output_dir
    )
    pairs_effective, dropped_reserved_cli = _strip_branch_reserved_cli_overrides(pairs_effective)
    result_dir_in_overrides = False
    if pairs_effective:
        result_dir_in_overrides = any(
            p.split("=", 1)[0].strip() == "RESULT_DIR"
            for p in pairs_effective
            if "=" in p
        )
        _apply_protocol_config_overrides(pairs_effective)

    if single_protocol is not None:
        ProtocolConfig.BRANCH_SINGLE_PROTOCOL = str(single_protocol).strip()
    if union_protocols is not None:
        ProtocolConfig.BRANCH_UNION_PROTOCOLS = str(union_protocols).strip()
    if external_protocol is not None:
        # External-only restriction; does not filter the MC train/distill pool.
        ProtocolConfig.EXTERNAL_PROTOCOL_ALLOWLIST = str(external_protocol).strip()

    if cc2_use is not None:
        ProtocolConfig.USE_CC2 = cc2_use
    _sync_cc2_whitelist_with_protocol_config()

    if branch_structure_mode is not None:
        ProtocolConfig.BRANCH_STRUCTURE_MODE = branch_structure_mode
    if feature_fusion is not None:
        ProtocolConfig.BRANCH_FEATURE_FUSION = _normalize_branch_feature_fusion(feature_fusion)
    if phase1_cls_fusion is not None:
        ProtocolConfig.PHASE1_CLS_FUSION = mc.normalize_phase1_cls_fusion(phase1_cls_fusion)
    if use_random_chemberta is True:
        ProtocolConfig.USE_RANDOM_CHEMBERTA = True
    if mse_alpha is not None:
        ProtocolConfig.PHASE1_DISTILL_MSE_ALPHA = float(mse_alpha)
    if branch_phase2_early_stop_metric is not None:
        ProtocolConfig.BRANCH_PHASE2_EARLY_STOP_METRIC = normalize_branch_phase2_early_stop_metric(
            branch_phase2_early_stop_metric
        )
    if phase1_teacher_mech_ag_ant_f1_min is not None:
        ProtocolConfig.PHASE1_TEACHER_MECH_AG_ANT_F1_MIN = float(phase1_teacher_mech_ag_ant_f1_min)
    if phase1_teacher_freeze_min_epochs is not None:
        ProtocolConfig.PHASE1_TEACHER_FREEZE_MIN_EPOCHS = int(phase1_teacher_freeze_min_epochs)
    if phase1_fixed_teacher_epochs is not None:
        ProtocolConfig.PHASE1_FIXED_TEACHER_EPOCHS = max(0, int(phase1_fixed_teacher_epochs))
    if phase1_co_adapt_teacher is not None:
        ProtocolConfig.PHASE1_CO_ADAPT_TEACHER = bool(phase1_co_adapt_teacher)
    if branch_curve_distill is not None:
        ProtocolConfig.BRANCH_CURVE_DISTILL = bool(branch_curve_distill)
    if branch_curve_tok_distill_weight is not None:
        ProtocolConfig.BRANCH_CURVE_TOK_DISTILL_WEIGHT = float(branch_curve_tok_distill_weight)
    if phase1_chem_biolink_teacher is not None:
        ProtocolConfig.PHASE1_CHEM_BIOLINK_TEACHER = bool(phase1_chem_biolink_teacher)
        ProtocolConfig.PHASE1_CHEM_PROTOCOL_TEACHER = ProtocolConfig.PHASE1_CHEM_BIOLINK_TEACHER
        ProtocolConfig.BRANCH_USE_TEXT_TEACHER = ProtocolConfig.PHASE1_CHEM_BIOLINK_TEACHER
    if phase1_distillation is not None:
        ProtocolConfig.PHASE1_DISTILLATION = bool(phase1_distillation)
    elif getattr(ProtocolConfig, "BRANCH_SKIP_PHASE1_DISTILL", False):
        ProtocolConfig.PHASE1_DISTILLATION = False
    elif getattr(ProtocolConfig, "BRANCH_CHEM_TEXT_DISTILL_TEACHER", False):
        ProtocolConfig.PHASE1_DISTILLATION = True
    if branch_text_teacher_weight is not None:
        ProtocolConfig.BRANCH_TEXT_TEACHER_WEIGHT = float(branch_text_teacher_weight)
    if branch_text_teacher_tokens_path is not None:
        ProtocolConfig.BRANCH_TEXT_TEACHER_TOKENS_PATH = Path(branch_text_teacher_tokens_path).expanduser().resolve()
    if bi_teacher_cache_path is not None:
        ProtocolConfig.TRAINED_BI_TEACHER_CACHE_PATH = Path(bi_teacher_cache_path).expanduser().resolve()
    if text_teacher_cache_path is not None:
        ProtocolConfig.TRAINED_TEXT_TEACHER_CACHE_PATH = Path(text_teacher_cache_path).expanduser().resolve()
    if bi_teacher_weights_path is not None:
        ProtocolConfig.TRAINED_BI_TEACHER_STATE_PATH = Path(bi_teacher_weights_path).expanduser().resolve()
    if text_teacher_weights_path is not None:
        ProtocolConfig.TRAINED_TEXT_TEACHER_STATE_PATH = Path(text_teacher_weights_path).expanduser().resolve()
    run_external_chemical_eval = evaluate_external_chemical is True

    if os.environ.get("LOCAL_RANK") is not None and int(os.environ["LOCAL_RANK"]) != 0:
        return
    ProtocolConfig.DDP = False
    ProtocolConfig.WORLD_SIZE = 1
    ProtocolConfig.LOCAL_RANK = 0
    if torch.cuda.is_available():
        gpu_id = getattr(ProtocolConfig, "GPU_ID", None)
        if gpu_id is None:
            gpu_id = int(os.environ.get("LOCAL_RANK", "0"))
        gpu_id = int(gpu_id)
        torch.cuda.set_device(gpu_id)
        ProtocolConfig.DEVICE = torch.device(f"cuda:{gpu_id}")

    base_dir = ProtocolConfig.RESULT_DIR
    if output_dir is not None:
        ProtocolConfig.RESULT_DIR = Path(output_dir).expanduser().resolve()
    elif not result_dir_in_overrides:
        ProtocolConfig.RESULT_DIR = base_dir.parent / f"{base_dir.name}_branch"
    ProtocolConfig.RESULT_DIR.mkdir(parents=True, exist_ok=True)
    tmpdir = _configure_tmpdir(ProtocolConfig)

    set_seed(
        ProtocolConfig.SEED,
        deterministic_cuda=getattr(ProtocolConfig, "DETERMINISTIC_CUDA", True),
    )
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(ProtocolConfig.RESULT_DIR / "train_mc_branch.log")],
        force=True,
    )
    for _k in dropped_reserved_cli:
        logging.warning(
            "Ignoring --set %s=... (reserved: enable external chemical eval only with --evaluate-external-chemical).",
            _k,
        )
    if dropped_result_dir_override:
        logging.warning(
            "--output-dir is set: ignoring --set RESULT_DIR (RESULT_DIR=%s)",
            ProtocolConfig.RESULT_DIR,
        )
    logging.info("runner: mc_ensemble branch student (single GPU)")
    logging.info(
        "Multiprocessing: file storage=%s (TMPDIR=%s)",
        tmpdir,
        os.environ.get("TMPDIR"),
    )
    log_core_knobs(ProtocolConfig)
    logging.info(
        "External chemical evaluation: %s (CLI --evaluate-external-chemical)",
        "on" if run_external_chemical_eval else "off (default)",
    )
    if bool(getattr(ProtocolConfig, "BRANCH_ASSERT_COLLAPSE_OUTCOME_MATCH", False)):
        _assert_outcome_collapse_matches_model()

    teacher_cls_df = mc.load_protocol_cls_teacher()
    train_df, val_df, test_df, full_df, dropped_cc2_curve_df = mc.load_and_prepare_data(teacher_cls_df)
    train_df_curve = mc.aggregate_curves_allowed_cc2(train_df)
    val_df_curve = mc.aggregate_curves_allowed_cc2(val_df)
    test_df_curve = mc.aggregate_curves_allowed_cc2(test_df)
    train_df_curve = mc.prepare_flat_outcome_labels(train_df_curve)
    val_df_curve = mc.prepare_flat_outcome_labels(val_df_curve)
    test_df_curve = mc.prepare_flat_outcome_labels(test_df_curve)

    protocol_names = sorted(str(p) for p in teacher_cls_df["Protocol_name"].astype(str).unique())
    protocol_to_idx = {name: i for i, name in enumerate(protocol_names)}
    custom_pool_path = resolve_branch_custom_pool_path(ProtocolConfig)
    union_protocols = resolve_branch_union_protocols(ProtocolConfig)
    if custom_pool_path is not None and union_protocols is not None:
        raise ValueError(
            "Set only one of BRANCH_CUSTOM_POOL_PATH or BRANCH_UNION_PROTOCOLS "
            f"(got pool={custom_pool_path}, union={union_protocols})."
        )
    # Pseudo-protocol names are registered via teacher overlay and may be absent from the stock CLS table.
    single_protocol = resolve_branch_single_protocol(
        protocol_names,
        ProtocolConfig,
        allow_missing=(custom_pool_path is not None or union_protocols is not None),
    )

    full_pool_df = pd.concat([train_df_curve, val_df_curve, test_df_curve], ignore_index=True)
    nd = full_pool_df.duplicated(subset=["SMILES", "Protocol_name"]).sum()
    if nd:
        full_pool_df = full_pool_df.drop_duplicates(subset=["SMILES", "Protocol_name"], keep="first")

    # Required so ``mc_balanced_pool_then_split_smiles`` sees ``activity_label_cc2`` and balances by CC2/branch
    # rules (non-mechanism actives from allowed CC2 only). Without this, balancing falls back to outcome_label
    # 1–3 vs 0 and drops all outcome_label=-1 rows — hiding non-mech CC2 actives.
    full_pool_df = add_branch_labels(full_pool_df)
    mc.log_mech_unknown_outcome_cc2_recovery(full_pool_df)
    using_custom_or_union_pool = False
    if union_protocols is not None:
        if single_protocol is None:
            raise ValueError(
                "BRANCH_UNION_PROTOCOLS requires --protocol / BRANCH_SINGLE_PROTOCOL "
                "as the fresh pseudo-protocol name for the pooled chemicals."
            )
        if single_protocol in union_protocols:
            raise ValueError(
                f"--protocol {single_protocol!r} collides with a source union protocol; "
                "choose a fresh pseudo-protocol name."
            )
        from build_protocol_union_pool import build_union_pool

        pool_mode = getattr(ProtocolConfig, "BRANCH_UNION_POOL_MODE", None)
        if pool_mode is not None:
            pm = str(pool_mode).strip()
            pool_mode = None if not pm or pm.lower() in ("none", "off", "false") else pm
        logging.info(
            "Building in-memory union pool: sources=%s → pseudo=%s (no pickle)",
            union_protocols,
            single_protocol,
        )
        full_pool_df, overlay_df, union_summary = build_union_pool(
            full_pool_df,
            teacher_cls_df,
            source_protocols=union_protocols,
            pseudo_protocol=single_protocol,
            pool_mode=pool_mode,
        )
        teacher_cls_df = apply_teacher_cls_overlay_df(
            teacher_cls_df,
            overlay_df,
            source_label=f"BRANCH_UNION_PROTOCOLS→{single_protocol}",
        )
        ProtocolConfig.BRANCH_SINGLE_PROTOCOL = single_protocol
        protocol_names, protocol_to_idx = rebuild_protocol_vocab_from_teacher(teacher_cls_df)
        if single_protocol not in protocol_to_idx:
            raise ValueError(
                f"Pseudo-protocol {single_protocol!r} missing from teacher CLS after in-memory "
                f"union overlay (n_protocols={len(protocol_names)})."
            )
        assert_custom_pool_teacher_coverage(full_pool_df, teacher_cls_df)
        apply_single_protocol_training_defaults(ProtocolConfig, full_pool_df)
        using_custom_or_union_pool = True
        logging.info(
            "BRANCH_UNION_PROTOCOLS: pseudo-protocol %s → MC pool rows=%s "
            "(active=%s inactive=%s); protocol vocab size=%s. Summary counts=%s",
            single_protocol,
            f"{len(full_pool_df):,}",
            f"{int(union_summary['counts'].get('union_active_total', 0)):,}",
            f"{int(union_summary['counts'].get('union_inactive_total', 0)):,}",
            f"{len(protocol_names):,}",
            {k: union_summary["counts"][k] for k in (
                "union_active_all_selected",
                "union_active_partial",
                "union_active_single",
                "cls_rule_avg_active",
                "cls_rule_active_only",
            ) if k in union_summary["counts"]},
        )
    elif custom_pool_path is not None:
        full_pool_df = load_custom_branch_pool(custom_pool_path)
        pool_protos = sorted(full_pool_df["Protocol_name"].astype(str).unique().tolist())
        if len(pool_protos) != 1:
            raise ValueError(
                "BRANCH_CUSTOM_POOL_PATH must contain exactly one Protocol_name (pseudo-protocol); "
                f"got {pool_protos!r}."
            )
        host = pool_protos[0]
        if single_protocol is not None and single_protocol != host:
            raise ValueError(
                f"--protocol / BRANCH_SINGLE_PROTOCOL={single_protocol!r} does not match "
                f"custom pool Protocol_name={host!r}."
            )
        single_protocol = host
        ProtocolConfig.BRANCH_SINGLE_PROTOCOL = host
        overlay_path = resolve_branch_custom_teacher_overlay_path(ProtocolConfig)
        if overlay_path is not None:
            teacher_cls_df = apply_teacher_cls_overlay(teacher_cls_df, overlay_path)
        else:
            logging.warning(
                "BRANCH_CUSTOM_POOL_PATH set without BRANCH_CUSTOM_TEACHER_OVERLAY_PATH; "
                "using stock teacher CLS for pool (SMILES, Protocol_name) keys."
            )
        # Register pseudo-protocol in the embedding vocab (stock CLS table does not contain it).
        protocol_names, protocol_to_idx = rebuild_protocol_vocab_from_teacher(teacher_cls_df)
        if host not in protocol_to_idx:
            raise ValueError(
                f"Pseudo-protocol {host!r} missing from teacher CLS after overlay "
                f"(n_protocols={len(protocol_names)}). Check BRANCH_CUSTOM_TEACHER_OVERLAY_PATH."
            )
        assert_custom_pool_teacher_coverage(full_pool_df, teacher_cls_df)
        apply_single_protocol_training_defaults(ProtocolConfig, full_pool_df)
        using_custom_or_union_pool = True
        logging.info(
            "BRANCH_CUSTOM_POOL_PATH: pseudo-protocol %s → MC pool rows=%s; "
            "protocol vocab size=%s (includes overlay).",
            host,
            f"{len(full_pool_df):,}",
            f"{len(protocol_names):,}",
        )
    elif single_protocol is not None:
        if single_protocol not in protocol_to_idx:
            raise ValueError(
                f"BRANCH_SINGLE_PROTOCOL / --protocol {single_protocol!r} is not in the teacher "
                f"Protocol_name set (n={len(protocol_names)})."
            )
        full_pool_df = filter_pool_to_single_protocol(full_pool_df, single_protocol)
        apply_single_protocol_training_defaults(ProtocolConfig, full_pool_df)

    # External: single / pseudo-protocol → one pass; else optional EXTERNAL_PROTOCOL_ALLOWLIST.
    if single_protocol is not None:
        ext_allow = getattr(ProtocolConfig, "EXTERNAL_PROTOCOL_ALLOWLIST", None)
        if ext_allow is not None and str(ext_allow).strip() and str(ext_allow).strip().lower() not in (
            "none",
            "all",
            "off",
            "full",
        ):
            logging.warning(
                "BRANCH_SINGLE_PROTOCOL=%s is set; ignoring EXTERNAL_PROTOCOL_ALLOWLIST=%r for external scoring.",
                single_protocol,
                ext_allow,
            )
        external_protocol_names = [single_protocol]
        logging.info(
            "External inference restricted to single protocol %s (matches BRANCH_SINGLE_PROTOCOL).",
            single_protocol,
        )
    else:
        external_protocol_names = resolve_external_protocol_allowlist(protocol_names, ProtocolConfig)

    apply_branch_train_loss_scope(
        full_pool_df, external_protocol_names, protocol_names, ProtocolConfig
    )

    use_meta_emb = bool(getattr(ProtocolConfig, "BRANCH_USE_ASSAY_METADATA_EMB", False))
    assay_metadata_vocabs = None
    assay_metadata_vocab_sizes = None
    if use_meta_emb:
        assay_metadata_vocabs = build_assay_metadata_vocabs(full_pool_df)
        assay_metadata_vocab_sizes = {k: len(v) for k, v in assay_metadata_vocabs.items()}
        logging.info(
            "BRANCH_USE_ASSAY_METADATA_EMB=True — assay metadata vocab sizes: %s",
            assay_metadata_vocab_sizes,
        )

    toxprint_by_smiles, toxprint_dim, toxprint_key_col = _branch_toxprint_from_cfg(ProtocolConfig)
    structure_mode_eff = _branch_structure_mode(ProtocolConfig, toxprint_by_smiles is not None)
    morgan_n_bits = int(getattr(ProtocolConfig, "BRANCH_MORGAN_N_BITS", 2048))
    global _ACTIVE_BRANCH_FP_RESOLVER
    _ACTIVE_BRANCH_FP_RESOLVER = build_branch_fingerprint_resolver(
        ProtocolConfig,
        toxprint_by_smiles,
        need_toxprint=structure_mode_needs_toxprint(structure_mode_eff),
        need_morgan=structure_mode_needs_morgan(structure_mode_eff),
        toxprint_generate_on_miss=_branch_toxprint_generate_on_miss(ProtocolConfig, structure_mode_eff),
    )
    if _ACTIVE_BRANCH_FP_RESOLVER is not None:
        parts = []
        if structure_mode_needs_toxprint(structure_mode_eff):
            parts.append(f"ToxPrint dim={toxprint_dim} (file lookup + pyCSRML on miss)")
        if structure_mode_needs_morgan(structure_mode_eff):
            parts.append(f"Morgan bits={morgan_n_bits}")
        logging.info(
            "Structure fingerprints: %s; structure_mode=%r.",
            ", ".join(parts) if parts else "none",
            structure_mode_eff,
        )
    if toxprint_by_smiles is not None:
        logging.info(
            "ToxPrint features — lookup %s ids (key=%r), toxprint_dim=%s, structure_mode(effective)=%r",
            f"{len(toxprint_by_smiles):,}",
            toxprint_key_col,
            toxprint_dim,
            structure_mode_eff,
        )
        _warn_branch_toxprint_lookup_empty(toxprint_by_smiles, structure_mode_eff)
    _warn_branch_toxprint_train_coverage(
        toxprint_by_smiles, full_pool_df, ProtocolConfig, structure_mode_eff
    )

    protocol_text_lookup: Optional[Dict[str, Dict[str, torch.Tensor]]] = None
    skip_phase1_distill = _branch_skip_phase1_distill(ProtocolConfig)
    _p1_skip_reason = _phase1_distill_skip_reason(ProtocolConfig)
    logging.info(
        "Phase 1 distillation gate: PHASE1_DISTILLATION=%s, TEACHER_TYPE=%r, skip=%s%s",
        bool(getattr(ProtocolConfig, "PHASE1_DISTILLATION", False)),
        str(getattr(ProtocolConfig, "TEACHER_TYPE", "bi")),
        skip_phase1_distill,
        f" ({_p1_skip_reason})" if _p1_skip_reason else "",
    )
    if structure_mode_eff == "chem_text":
        protocol_text_lookup = _load_branch_protocol_text_lookup(ProtocolConfig)
        if not protocol_text_lookup:
            raise ValueError(
                "BRANCH_STRUCTURE_MODE=chem_text requires a valid BRANCH_TEXT_TEACHER_TOKENS_PATH "
                "(build with text_teacher_protocol_cache.py)."
            )
        tt_ct = str(getattr(ProtocolConfig, "TEACHER_TYPE", "bi")).strip().lower()
        if skip_phase1_distill:
            logging.info(
                "chem_text: %d protocols with text tokens; Phase 1 distillation off — %s",
                len(protocol_text_lookup),
                _p1_skip_reason or "unknown",
            )
        else:
            logging.info(
                "chem_text: %d protocols with text tokens; deploy = ChemBERTa×text only; "
                "Phase 1 will distill fused z toward TEACHER_TYPE=%r (assay CLS / bi-DR — train pairs only).",
                len(protocol_text_lookup),
                tt_ct,
            )

    log_pair_level_chem_protocol_pair_counts(
        full_pool_df,
        "full MC pool (deduplicated train∪val∪test curves; before each mc_iter balanced pool + SMILES split)",
    )
    log_protocol_branch_routing_once(full_pool_df)

    eval_dropped_cc2 = bool(getattr(ProtocolConfig, "BRANCH_EVAL_DROPPED_CC2_POOL", False))
    dropped_cc2_df_curve = pd.DataFrame()
    dropped_cc2_loader = None
    accum_mech_dropped_probs = defaultdict(
        lambda: {"p_mech": [], "branch_true": None, "outcome_true": None, "cas": "", "sample_name": ""}
    )
    accum_nonmech_dropped_probs = defaultdict(
        lambda: {"p_nonmech": [], "branch_true": None, "outcome_true": None, "cas": "", "sample_name": ""}
    )
    if eval_dropped_cc2 and dropped_cc2_curve_df is not None and len(dropped_cc2_curve_df) > 0:
        dropped_cc2_df_curve = mc.prepare_flat_outcome_labels(dropped_cc2_curve_df.copy())
        dropped_cc2_df_curve = add_branch_labels_outcome_only_reference(dropped_cc2_df_curve)
        obs_path = ProtocolConfig.RESULT_DIR / "dropped_cc2_curve_observed.csv"
        dropped_cc2_df_curve.to_csv(obs_path, index=False)
        logging.info(
            "Disallowed Curve_class2 holdout: wrote %s (%s rows). Reference branch labels = outcome_collapsed "
            "(see compute_branch_label_arrays_outcome_only; training CC2 gate does not apply).",
            obs_path,
            f"{len(dropped_cc2_df_curve):,}",
        )
        dropped_ds = BranchProtocolDataset(
            dropped_cc2_df_curve,
            teacher_cls_df,
            protocol_to_idx,
            metadata_vocabs=assay_metadata_vocabs if use_meta_emb else None,
            toxprint_by_smiles=toxprint_by_smiles,
            toxprint_dim=toxprint_dim,
            toxprint_key_col=toxprint_key_col,
            protocol_text_lookup=protocol_text_lookup,
        )
        dropped_cc2_loader = DataLoader(
            dropped_ds,
            batch_size=ProtocolConfig.BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_branch,
            **_branch_dl_kwargs(ProtocolConfig, train=False),
        )
    elif eval_dropped_cc2:
        logging.info(
            "BRANCH_EVAL_DROPPED_CC2_POOL=True but the disallowed-CC2 pool is empty (no teacher-covered replicates) — "
            "skip holdout eval."
        )

    protocol_branch_map = build_protocol_branch_map(full_pool_df)
    protocol_mode_map = build_protocol_mode_map(full_pool_df)
    for _pn in protocol_names:
        if _pn not in protocol_branch_map:
            protocol_branch_map[str(_pn)] = -1
            logging.warning(
                "Protocol %r has no rows in full_pool_df; external routing branch_is_mech=-1 (unknown).",
                _pn,
            )
        if str(_pn) not in protocol_mode_map:
            protocol_mode_map[str(_pn)] = ""
    protocol_assay_meta = _build_protocol_assay_meta_tensors(
        teacher_cls_df, protocol_names, assay_metadata_vocabs if use_meta_emb else None
    )
    if run_external_chemical_eval:
        external_df_base, _ = load_and_filter_external(ProtocolConfig)
    else:
        external_df_base = None
        logging.info(
            "Skipping external CSV load, per-iter external prediction, and external SMILES in the ChemBERTa cache "
            "(omit --evaluate-external-chemical for default)."
        )
    external_accum = defaultdict(_make_external_accum)
    external_df_for_mc = None
    n_external_chemicals = len(external_df_base) if external_df_base is not None else 0
    if external_df_base is not None:
        logging.info(
            "External prediction: %s chemicals × %s protocols after load/filter "
            "(teacher panel has %s protocols; MC training pool %s); "
            "similarity vs all Tox21 SMILES in full MC pool is computed once before MC.",
            f"{n_external_chemicals:,}",
            f"{len(external_protocol_names):,}",
            f"{len(protocol_names):,}",
            (
                f"restricted to {single_protocol}"
                if single_protocol is not None
                else "uses all protocols in balanced draws"
            ),
        )
        logging.info(
            "Assay backbone: Tox21 teacher CLS from %s (assay_backbone_best.pt); "
            "foundation (100%% data) for external assay space: %s and %s/foundation_model.pt.",
            ProtocolConfig.ASSAY_CLS_PATH,
            getattr(ProtocolConfig, "ASSAY_CLS_FOUNDATION_PATH", ""),
            ProtocolConfig.ASSAY_BACKBONE_DIR,
        )

    # Default False matches config.py (opt-in excluded-pool eval).
    eval_excluded_pool = bool(getattr(ProtocolConfig, "BRANCH_EVAL_EXCLUDED_POOL", False))
    a_cc2_pool = pd.to_numeric(full_pool_df["activity_label_cc2"], errors="coerce").fillna(-1).astype(int)
    excluded_pool_df = full_pool_df.loc[a_cc2_pool == -1].copy()
    excluded_loader = None

    val_subset_frac = max(0.01, min(1.0, float(getattr(ProtocolConfig, "VAL_SUBSET_FRACTION", 1.0))))
    if val_subset_frac < 1.0:
        logging.warning(
            "VAL_SUBSET_FRACTION=%.3f < 1.0: Phase 1/2 early stopping uses a random subset of val (noisier best checkpoint). "
            "Use 1.0 for full-val early stopping.",
            val_subset_frac,
        )

    use_random_chemberta = getattr(ProtocolConfig, "USE_RANDOM_CHEMBERTA", False)
    # Build the precomputed SMILES cache whenever any stage can legally reuse a frozen ChemBERTa encoder.
    use_cache = not use_random_chemberta and (
        bool(getattr(ProtocolConfig, "FREEZE_CHEMBERTA_DISTILL", False))
        or bool(getattr(ProtocolConfig, "FREEZE_CHEMBERTA_OUTCOME", False))
        or _branch_phase2_chemberta_frozen_all(ProtocolConfig)
    )
    h_chem_cache = None
    if use_cache:
        # One disk load of ChemBERTa; each MC student deepcopies that in-memory copy.
        shared_tokenizer, shared_chemberta = load_chemberta_pair(ProtocolConfig.CHEM_MODEL_NAME)
        # Build one global SMILES cache for every dataset that may legally reuse a frozen ChemBERTa encoder.
        # External SMILES are included here too when external prediction is enabled because
        # ``external_df_base`` is loaded before this block. If ``cache_eval`` later becomes None
        # (e.g. Phase 2 used live ChemBERTa forwards), external prediction falls back to live model
        # forwards rather than cache lookups for that iteration.
        u = (
            set(train_df_curve["SMILES"].astype(str).str.strip())
            | set(val_df_curve["SMILES"].astype(str).str.strip())
            | set(test_df_curve["SMILES"].astype(str).str.strip())
        )
        if eval_dropped_cc2 and dropped_cc2_curve_df is not None and len(dropped_cc2_curve_df) > 0:
            u |= set(dropped_cc2_curve_df["SMILES"].astype(str).str.strip())
        if external_df_base is not None:
            u |= set(external_df_base["SMILES"].astype(str).str.strip())
            u |= set(_full_pool_reference_smiles(full_pool_df))
        _chem_cache_store = str(getattr(ProtocolConfig, "CHEMBERTA_EMBEDDING_CACHE", "tokens"))
        if str(structure_mode_eff) == "chem_text" and mc._normalize_chem_embedding_cache_store(_chem_cache_store) == "mean":
            raise ValueError(
                "CHEMBERTA_EMBEDDING_CACHE=mean is for the mean-pool student (CLS teacher, including FiLM). "
                "chem_text needs token states: --set CHEMBERTA_EMBEDDING_CACHE=tokens."
            )
        h_chem_cache = mc.compute_chem_embedding_cache(
            shared_chemberta,
            shared_tokenizer,
            list(u),
            ProtocolConfig.DEVICE,
            store=_chem_cache_store,
        )
        del shared_chemberta, shared_tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    elif external_df_base is not None and getattr(ProtocolConfig, "EXTERNAL_SIMILARITY_FILTER", None):
        logging.warning(
            "EXTERNAL_SIMILARITY_FILTER is set but ChemBERTa cache was not built (similarity columns skipped); "
            "filter will keep all chemicals until cache is available."
        )

    if external_df_base is not None:
        tox21_ref_smiles = _full_pool_reference_smiles(full_pool_df)
        external_df_for_mc = external_df_base.copy()
        # Structural similarity for external TSV (Morgan Tanimoto); not ChemBERTa.
        morgan_bits = int(getattr(ProtocolConfig, "BRANCH_MORGAN_N_BITS", 2048))
        external_df_for_mc = compute_external_morgan_similarity_to_reference_smiles(
            external_df_for_mc,
            tox21_ref_smiles,
            radius=2,
            n_bits=morgan_bits,
        )
        # Optional ChemBERTa quantile filter only when EXTERNAL_SIMILARITY_FILTER is set.
        filt = getattr(ProtocolConfig, "EXTERNAL_SIMILARITY_FILTER", None)
        if filt is not None and str(filt).strip().lower() not in ("", "none", "all", "off"):
            if h_chem_cache is None:
                logging.warning(
                    "EXTERNAL_SIMILARITY_FILTER=%r set but ChemBERTa cache unavailable; skipping quantile filter.",
                    filt,
                )
            else:
                external_df_for_mc = compute_external_similarity_to_reference_smiles(
                    external_df_for_mc, h_chem_cache, tox21_ref_smiles
                )
                external_df_for_mc = apply_external_similarity_filter(external_df_for_mc, ProtocolConfig)
        n_external_chemicals = len(external_df_for_mc)
        logging.info(
            "External chemicals for MC scoring: %s (Morgan annotated vs %s Tox21 SMILES).",
            f"{n_external_chemicals:,}",
            f"{len(tox21_ref_smiles):,}",
        )
        # Prefetch ToxPrint once for all external SMILES into resolver cache + matrix cache.
        # MC iters reuse ``_EXTERNAL_FP_CACHE`` (no per-protocol / per-iter regenerate).
        if (
            _ACTIVE_BRANCH_FP_RESOLVER is not None
            and structure_mode_needs_toxprint(structure_mode_eff)
        ):
            ext_smi = external_df_for_mc["SMILES"].astype(str).str.strip().tolist()
            logging.info(
                "Prefetching ToxPrint for %s external chemicals once (file lookup; generate only on miss)…",
                f"{len(ext_smi):,}",
            )
            ext_tox = _ACTIVE_BRANCH_FP_RESOLVER.batch_toxprint(ext_smi)
            _EXTERNAL_FP_CACHE.clear()
            _EXTERNAL_FP_CACHE["n"] = len(ext_smi)
            _EXTERNAL_FP_CACHE["toxprint"] = ext_tox
            n_nonzero = int(np.count_nonzero(np.any(ext_tox != 0, axis=1)))
            logging.info(
                "External ToxPrint prefetch done: matrix %s, non-zero rows=%s/%s, resolver cache=%s.",
                tuple(ext_tox.shape),
                f"{n_nonzero:,}",
                f"{len(ext_smi):,}",
                f"{len(_ACTIVE_BRANCH_FP_RESOLVER._cache_toxprint):,}",
            )
            if n_nonzero < int(0.95 * max(len(ext_smi), 1)):
                logging.warning(
                    "External ToxPrint coverage only %.1f%% after prefetch — check "
                    "EXTERNAL_TOXPRINT_FEATURES_PATH matches filtered EXTERNAL_DATA_PATH SMILES "
                    "(or allow generate-on-miss).",
                    100.0 * n_nonzero / max(len(ext_smi), 1),
                )

    chem_dim = from_pretrained_local(
        AutoConfig.from_pretrained, ProtocolConfig.CHEM_MODEL_NAME
    ).hidden_size
    dr_dim = None
    num_dr_tokens = 15
    _cls_d = int(getattr(ProtocolConfig, "CLS_DIM", 768))
    if "dr_tokens" in teacher_cls_df.columns:
        arr = np.asarray(teacher_cls_df["dr_tokens"].iloc[0])
        if arr.ndim >= 2:
            dr_dim = int(arr.shape[-1])
            num_dr_tokens = int(arr.shape[0])
        else:
            flat = int(arr.size)
            if flat % _cls_d == 0 and flat >= _cls_d:
                dr_dim = _cls_d
                num_dr_tokens = flat // _cls_d
            else:
                dr_dim = flat
                num_dr_tokens = _infer_num_dr_tokens(teacher_cls_df["dr_tokens"].iloc[0], dr_dim)
                logging.warning(
                    "1D teacher dr_tokens length %s is not a multiple of CLS_DIM=%s; inferred num_dr_tokens=%s "
                    "(legacy path — prefer 2D [num_tokens, token_dim] storage).",
                    flat,
                    _cls_d,
                    num_dr_tokens,
                )

    phase1_co_adapt = mc.phase1_co_adapt_enabled(ProtocolConfig)
    phase1_scalar_mix = mc.phase1_cls_scalar_mix_enabled(ProtocolConfig)
    phase1_cls_film = mc.phase1_cls_film_enabled(ProtocolConfig)
    phase1_live_cls = phase1_co_adapt or phase1_scalar_mix or phase1_cls_film
    if phase1_live_cls and not skip_phase1_distill:
        if phase1_cls_film:
            _live_cls_kind = "FiLM(chem; assay_CLS)"
        elif phase1_co_adapt:
            _live_cls_kind = "full concat co-adapt"
        else:
            _live_cls_kind = "scalar mix w·chem+(1-w)·assay"
        logging.info(
            "Phase 1 live CLS teacher enabled (%s; PHASE1_CLS_FUSION=%s, Phase 2 BRANCH_FEATURE_FUSION=%s) "
            "— skipping static TEACHER_EMBEDDING_CACHE build.",
            _live_cls_kind,
            mc.phase1_cls_fusion_mode(ProtocolConfig),
            getattr(ProtocolConfig, "BRANCH_FEATURE_FUSION", "concat"),
        )
    if h_chem_cache is not None and not skip_phase1_distill and not phase1_live_cls:
        mc.setup_trained_teacher_caches_for_branch(
            train_df,
            val_df,
            test_df,
            teacher_cls_df,
            h_chem_cache,
            chem_dim=chem_dim,
            dr_dim=dr_dim,
        )
        # Stock BioLink cache is keyed by real assays; map onto pseudo-protocol via emb_protocols.
        if using_custom_or_union_pool:
            inject_custom_pool_text_teacher_cache(full_pool_df)
    elif skip_phase1_distill and structure_mode_eff == "chem_text":
        logging.info(
            "chem_text: no teacher embedding cache (Phase 1 off); Phase 2 branch CE only."
        )

    # Phase 2: branch CE + optional joint AC50 only (no teacher-logit KL).
    if eval_excluded_pool and len(excluded_pool_df) > 0:
        br_ex = pd.to_numeric(excluded_pool_df["branch_is_mech"], errors="coerce").fillna(-1).astype(int)
        logging.info(
            "Excluded-from-MC-pool eval set (activity_label_cc2==-1): %s (SMILES×Protocol) pairs — "
            "mechanism Mode=%s, non-mech Mode=%s, unknown Mode=%s",
            f"{len(excluded_pool_df):,}",
            f"{int((br_ex == 1).sum()):,}",
            f"{int((br_ex == 0).sum()):,}",
            f"{int((br_ex < 0).sum()):,}",
        )
        excluded_ds = BranchProtocolDataset(
            excluded_pool_df,
            teacher_cls_df,
            protocol_to_idx,
            metadata_vocabs=assay_metadata_vocabs,
            toxprint_by_smiles=toxprint_by_smiles,
            toxprint_dim=toxprint_dim,
            toxprint_key_col=toxprint_key_col,
            protocol_text_lookup=protocol_text_lookup,
        )
        excluded_loader = DataLoader(
            excluded_ds,
            batch_size=ProtocolConfig.BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_branch,
            **_branch_dl_kwargs(ProtocolConfig, train=False),
        )
    elif eval_excluded_pool:
        logging.info(
            "Excluded-from-MC-pool eval: no rows with activity_label_cc2==-1 (skip separate excluded test pass)."
        )

    mc_metrics = {"val": [], "test": [], "excluded": [], "test_per_protocol": []}
    if dropped_cc2_loader is not None:
        mc_metrics["dropped_cc2"] = []
    report_ext_proto_test = should_report_external_protocol_test(
        external_protocol_names,
        protocol_names,
        single_protocol=single_protocol,
    )
    if report_ext_proto_test:
        mc_metrics["test_external_protocol"] = []
        logging.info(
            "Will report Tox21 MC test metrics restricted to --external-protocol allowlist "
            "(%s protocol(s)): %s (in addition to pan-branch TEST).",
            len(external_protocol_names),
            ", ".join(external_protocol_names[:8])
            + (" ..." if len(external_protocol_names) > 8 else ""),
        )
    external_labels = load_external_branch_labels(ProtocolConfig) if run_external_chemical_eval else None
    external_eval_thresholds = _parse_external_eval_thresholds(ProtocolConfig) if external_labels else []
    if external_labels:
        mc_metrics["external_lopac"] = []
        mc_metrics["external_lopac_ensemble"] = []
        logging.info(
            "Labeled external eval on: thresholds=%s (per-iter mean±SD + final ensemble).",
            external_eval_thresholds,
        )
    test_pred_accum = defaultdict(_make_test_pred_accum)
    test_label_pool = _empty_test_label_pool()
    write_test_pred_csvs = bool(getattr(ProtocolConfig, "BRANCH_WRITE_TEST_PREDICTION_CSVS", True))
    accum_mech_test_probs = defaultdict(
        lambda: {"p_mech": [], "branch_true": None, "outcome_true": None, "cas": "", "sample_name": ""}
    )
    accum_nonmech_test_probs = defaultdict(
        lambda: {"p_nonmech": [], "branch_true": None, "outcome_true": None, "cas": "", "sample_name": ""}
    )
    mc_test_split_stats = []
    thr_metric = getattr(ProtocolConfig, "BRANCH_ACTIVITY_THRESHOLD_METRIC", "binary_f1")
    thr_step = float(getattr(ProtocolConfig, "BRANCH_ACTIVITY_THRESHOLD_STEP", 0.05))
    thr_fixed, thr_tune = _parse_activity_threshold(ProtocolConfig)

    logging.info(
        "MC note: each iteration uses seed=SEED+iter — new inactive subsample (RNG seed+1) and new SMILES order "
        "for train/val/test (RNG seed+2). Actives use full pool when MC_ACTIVE_SAMPLE_FRAC=1.0. "
        "Split is by SMILES (70/15/15 default), not by separately randomizing actives vs inactives. "
        "Reported test metrics are averaged over iterations (each on its own test partition). "
        "Ensemble CSV means probs/AC50 over iterations where each (SMILES, Protocol) appeared in test."
    )
    n_mc_total = int(ProtocolConfig.N_MC_ITERATIONS)
    mc_range_start, mc_range_end = resolve_mc_iter_range(
        n_mc_total,
        mc_iter_start=mc_iter_start,
        mc_iter_end=mc_iter_end,
        mc_shard_index=mc_shard_index,
        mc_num_shards=mc_num_shards,
    )
    is_mc_shard_run = mc_range_start > 0 or mc_range_end < n_mc_total
    n_mc_this_run = mc_range_end - mc_range_start
    if is_mc_shard_run:
        shard_label = (
            f"shard {mc_shard_index}/{mc_num_shards}" if mc_shard_index is not None else "partial range"
        )
        logging.info(
            "MC sharding: running global iters [%s, %s) (%s steps) of N_MC_ITERATIONS=%s (%s). "
            "Merge with: python merge_branch_mc_shards.py --shard-dirs ... --output-dir ...",
            mc_range_start,
            mc_range_end,
            n_mc_this_run,
            n_mc_total,
            shard_label,
        )
    tt_pre = getattr(ProtocolConfig, "TEACHER_TYPE", "bi")
    phase1_shuffle_ablation = tt_pre != "none" and bool(
        getattr(ProtocolConfig, "USE_SHUFFLE_DR_PROTOCOL", False)
    )
    if bool(getattr(ProtocolConfig, "USE_SHUFFLE_DR_PROTOCOL", False)):
        logging.info(
            "USE_SHUFFLE_DR_PROTOCOL=True: Phase 1 distillation shuffles protocol_indices + dr_tokens per batch "
            "(batch-level, not branch-specific). Phase 2 uses true pairing — see module docstring."
        )

    for mc_iter in range(mc_range_start, mc_range_end):
        if mc_iter == mc_range_start:
            logging.info(
                "Branch runner DataLoader workers: train=%s eval=%s (config BRANCH_DATALOADER_NUM_WORKERS / "
                "BRANCH_EVAL_NUM_WORKERS; or raise `ulimit -n` if EMFILE persists).",
                _branch_num_train_workers(ProtocolConfig),
                _branch_num_eval_workers(ProtocolConfig),
            )
        step_i = mc_iter - mc_range_start + 1
        logging.info(
            f"\n{'=' * 70}\nMONTE CARLO BRANCH {mc_iter + 1}/{n_mc_total}"
            + (f"  (shard step {step_i}/{n_mc_this_run})" if is_mc_shard_run else "")
            + f"\n{'=' * 70}"
        )
        set_seed(
            ProtocolConfig.SEED + mc_iter,
            deterministic_cuda=getattr(ProtocolConfig, "DETERMINISTIC_CUDA", True),
        )
        seed = ProtocolConfig.SEED + mc_iter
        write_iter_outcome_txt = _should_write_branch_iter_text_reports(
            mc_iter,
            n_mc_total,
            int(getattr(ProtocolConfig, "BRANCH_ITER_TEXT_REPORT_EVERY", 10)),
        )

        balanced_train_df_curve, balanced_val_df_curve, balanced_test_df_curve = mc.mc_balanced_pool_then_split_smiles(
            full_pool_df,
            seed,
            ProtocolConfig.INACTIVE_RATIO,
            **_mc_balance_kwargs_from_cfg(ProtocolConfig),
        )
        log_branch_label_counts(balanced_train_df_curve, f"mc_iter{mc_iter} train")
        log_branch_label_counts(balanced_val_df_curve, f"mc_iter{mc_iter} val")
        log_branch_label_counts(balanced_test_df_curve, f"mc_iter{mc_iter} test")

        external_df_this_iter = external_df_for_mc if external_df_base is not None else None

        val_ds = BranchProtocolDataset(
            balanced_val_df_curve, teacher_cls_df, protocol_to_idx,
            metadata_vocabs=assay_metadata_vocabs,
            toxprint_by_smiles=toxprint_by_smiles,
            toxprint_dim=toxprint_dim,
            toxprint_key_col=toxprint_key_col,
            protocol_text_lookup=protocol_text_lookup,
        )
        test_ds = BranchProtocolDataset(
            balanced_test_df_curve, teacher_cls_df, protocol_to_idx,
            metadata_vocabs=assay_metadata_vocabs,
            toxprint_by_smiles=toxprint_by_smiles,
            toxprint_dim=toxprint_dim,
            toxprint_key_col=toxprint_key_col,
            protocol_text_lookup=protocol_text_lookup,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=ProtocolConfig.BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_branch,
            **_branch_dl_kwargs(ProtocolConfig, train=False),
        )
        n_val_bt = len(val_ds)
        if n_val_bt == 0:
            val_loader_early = None
        else:
            n_early_bt = max(1, int(n_val_bt * val_subset_frac))
            rng_val_bt = np.random.default_rng(seed + 50_000)
            val_df_meta = getattr(val_ds, "df", None)
            if isinstance(val_df_meta, pd.DataFrame) and "branch_is_mech" in val_df_meta.columns:
                br_val = pd.to_numeric(val_df_meta["branch_is_mech"], errors="coerce").fillna(-1).astype(int).to_numpy()
            else:
                br_val = np.full(n_val_bt, -1, dtype=np.int64)
            groups = {g: np.flatnonzero(br_val == g) for g in (-1, 0, 1)}
            nonempty_groups = {g: idx for g, idx in groups.items() if len(idx) > 0}
            if len(nonempty_groups) <= 1:
                idx_e = rng_val_bt.choice(n_val_bt, size=n_early_bt, replace=False).tolist()
            else:
                n_target = min(n_early_bt, n_val_bt)
                picks = []
                remaining = n_target
                group_items = sorted(nonempty_groups.items(), key=lambda kv: kv[0])
                total_nonempty = sum(len(idx) for _, idx in group_items)
                for pos, (_g, idxs) in enumerate(group_items):
                    groups_left = len(group_items) - pos
                    # Proportional allocation with at least one example per represented branch.
                    raw_take = int(round(n_target * len(idxs) / max(1, total_nonempty)))
                    min_take = 1 if remaining >= groups_left else 0
                    take = max(min_take, raw_take)
                    take = min(take, len(idxs), remaining - (groups_left - 1))
                    if take > 0:
                        picks.extend(rng_val_bt.choice(idxs, size=take, replace=False).tolist())
                        remaining -= take
                if remaining > 0:
                    all_idx = np.arange(n_val_bt, dtype=np.int64)
                    chosen_arr = np.array(picks, dtype=np.int64)
                    leftovers = np.setdiff1d(all_idx, chosen_arr, assume_sorted=False)
                    if len(leftovers) > 0:
                        extra_take = min(remaining, len(leftovers))
                        picks.extend(rng_val_bt.choice(leftovers, size=extra_take, replace=False).tolist())
                idx_e = sorted(picks)
            val_loader_early = DataLoader(
                Subset(val_ds, idx_e),
                batch_size=ProtocolConfig.BATCH_SIZE,
                shuffle=False,
                collate_fn=collate_branch,
                **_branch_dl_kwargs(ProtocolConfig, train=False),
            )
        test_loader = DataLoader(
            test_ds,
            batch_size=ProtocolConfig.BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_branch,
            **_branch_dl_kwargs(ProtocolConfig, train=False),
        )

        if structure_mode_eff == "chem_text" and protocol_text_lookup is not None:
            allowed_text = set(protocol_text_lookup.keys())
            n_bt = len(balanced_train_df_curve)
            balanced_train_df_curve = balanced_train_df_curve[
                balanced_train_df_curve["Protocol_name"].astype(str).str.strip().isin(allowed_text)
            ].copy()
            if len(balanced_train_df_curve) < n_bt:
                logging.info(
                    "chem_text: dropped %d / %d balanced-train rows (protocol missing text tokens).",
                    n_bt - len(balanced_train_df_curve),
                    n_bt,
                )

        balanced_train_ds = BranchProtocolDataset(
            balanced_train_df_curve, teacher_cls_df, protocol_to_idx,
            metadata_vocabs=assay_metadata_vocabs,
            toxprint_by_smiles=toxprint_by_smiles,
            toxprint_dim=toxprint_dim,
            toxprint_key_col=toxprint_key_col,
            protocol_text_lookup=protocol_text_lookup,
        )
        mechanism_w, nonmech_w = compute_branch_weights(balanced_train_df_curve)

        if structure_mode_eff == "chem_text":
            if use_random_chemberta:
                raise ValueError("--use-random-chemberta is not supported with BRANCH_STRUCTURE_MODE=chem_text.")
            text_dim = int(next(iter(protocol_text_lookup.values()))["tokens"].size(-1))
            text_max_len = max(int(v["tokens"].size(0)) for v in protocol_text_lookup.values())
            student = BranchChemTextFusionModel(
                ProtocolConfig.CHEM_MODEL_NAME,
                chem_dim=chem_dim,
                text_dim=text_dim,
                text_max_len=text_max_len,
                cls_dim=ProtocolConfig.CLS_DIM,
                hidden_dim=ProtocolConfig.HIDDEN_DIM,
                dropout=ProtocolConfig.DROPOUT,
                freeze_chemberta=ProtocolConfig.FREEZE_CHEMBERTA_DISTILL,
                unfreeze_top_n=getattr(ProtocolConfig, "CHEMBERTA_UNFREEZE_TOP_N", 0),
            ).to(ProtocolConfig.DEVICE)
        else:
            use_cls_concat = getattr(ProtocolConfig, "TEACHER_TYPE", "bi") == "cls"
            feature_fusion = _normalize_branch_feature_fusion(
                getattr(ProtocolConfig, "BRANCH_FEATURE_FUSION", "concat")
            )
            logging.info(
                "BranchMeanPoolStudent feature_fusion=%s structure_mode=%s",
                feature_fusion,
                structure_mode_eff,
            )
            student = BranchMeanPoolStudent(
                chem_model_name=ProtocolConfig.CHEM_MODEL_NAME,
                num_protocols=len(protocol_names),
                cls_dim=ProtocolConfig.CLS_DIM,
                hidden_dim=ProtocolConfig.HIDDEN_DIM,
                dropout=ProtocolConfig.DROPOUT,
                num_dr_tokens=num_dr_tokens,
                dr_token_dim=dr_dim,
                freeze_chemberta=ProtocolConfig.FREEZE_CHEMBERTA_DISTILL,
                unfreeze_top_n=getattr(ProtocolConfig, "CHEMBERTA_UNFREEZE_TOP_N", 0),
                use_cls_concat_teacher=use_cls_concat,
                assay_metadata_vocab_sizes=assay_metadata_vocab_sizes if use_meta_emb else None,
                structure_mode=structure_mode_eff,
                toxprint_dim=toxprint_dim,
                morgan_n_bits=morgan_n_bits,
                feature_fusion=feature_fusion,
            ).to(ProtocolConfig.DEVICE)
            if use_random_chemberta:
                destroy_chemberta(student)
                reset_and_freeze_protocol_embedding(student)

        tt = getattr(ProtocolConfig, "TEACHER_TYPE", "bi")
        teacher_module_phase1 = None
        if (
            tt == "cls"
            and not skip_phase1_distill
            and h_chem_cache is not None
        ):
            if phase1_cls_film:
                teacher_module_phase1 = mc.ClsFiLMTeacher(
                    chem_dim=chem_dim,
                    assay_cls_dim=int(ProtocolConfig.CLS_DIM),
                    cls_dim=int(ProtocolConfig.CLS_DIM),
                    hidden_dim=int(ProtocolConfig.HIDDEN_DIM),
                    dropout=float(ProtocolConfig.DROPOUT),
                ).to(ProtocolConfig.DEVICE)
            elif phase1_co_adapt:
                teacher_module_phase1 = mc.ClsConcatTeacher(
                    chem_dim=chem_dim,
                    assay_cls_dim=int(ProtocolConfig.CLS_DIM),
                    cls_dim=int(ProtocolConfig.CLS_DIM),
                    hidden_dim=int(ProtocolConfig.HIDDEN_DIM),
                    dropout=float(ProtocolConfig.DROPOUT),
                ).to(ProtocolConfig.DEVICE)
            elif phase1_scalar_mix:
                teacher_module_phase1 = mc.ClsScalarMixTeacher(
                    cls_dim=int(ProtocolConfig.CLS_DIM),
                    hidden_dim=int(ProtocolConfig.HIDDEN_DIM),
                    dropout=float(ProtocolConfig.DROPOUT),
                ).to(ProtocolConfig.DEVICE)
        if not skip_phase1_distill:
            if str(tt).strip().lower() == "none":
                logging.info(
                    "Phase 1: Chem×BioLinkBERT-only distillation (no DR/CLS primary teacher; "
                    "PHASE1_CHEM_BIOLINK_TEACHER)."
                )
            else:
                logging.info("Phase 1: distillation (primary teacher=%s)", tt)
            student.set_chemberta_freeze(ProtocolConfig.FREEZE_CHEMBERTA_DISTILL)
            mc.train_student_distillation_mc(
                balanced_train_ds,
                val_loader_early,
                _DistillForwardWrapper(student),
                ProtocolConfig,
                protocol_to_idx,
                teacher_cls_df,
                mc_iter,
                teacher_module=teacher_module_phase1,
                teacher_ema=None,
                h_chem_cache=None if use_random_chemberta else h_chem_cache,
                train_num_workers=_branch_num_train_workers(ProtocolConfig),
                phase1_collate_fn=collate_branch,
                mechanism_w=mechanism_w,
                nonmech_w=nonmech_w,
            )
        else:
            if skip_phase1_distill:
                logging.info(
                    "Phase 1: skipped (%s; structure_mode=%s).",
                    _phase1_distill_skip_reason(ProtocolConfig) or "unknown",
                    structure_mode_eff,
                )
            student.set_chemberta_freeze(_branch_phase2_freeze_chemberta_for_epoch(ProtocolConfig, 0))

        joint_ac50, run_phase2b = _branch_ac50_flags(ProtocolConfig)
        if phase1_shuffle_ablation:
            logging.warning(
                "Phase 2 uses true chem×protocol×DR pairing (branch CE not shuffled) after Phase 1 trained under "
                "USE_SHUFFLE_DR_PROTOCOL — end-to-end metrics mix mismatched-pretraining with correct-supervision fine-tuning; "
                "interpret Phase 2 / exports accordingly or disable Phase 2 for a Phase-1-only shuffle ablation."
            )
        logging.info(
            "Phase 2: branch outcome%s",
            " + AC50 (joint)" if joint_ac50 else " (mech + non-mech branch CE only)",
        )
        student.set_chemberta_freeze(_branch_phase2_freeze_chemberta_for_epoch(ProtocolConfig, 0))
        _, eval_can_use_precomputed_cache = train_protocol_conditioned_phase2(
            balanced_train_ds, val_loader_early, student, ProtocolConfig, mechanism_w, nonmech_w, mc_iter,
            h_chem_cache=None if use_random_chemberta else (h_chem_cache if use_cache else None),
        )

        rd = Path(ProtocolConfig.RESULT_DIR)
        rd.mkdir(parents=True, exist_ok=True)
        if bool(getattr(ProtocolConfig, "BRANCH_SAVE_CHECKPOINTS", True)):
            out_path = rd / f"branch_outcome_mc{mc_iter}.pt"
            torch.save(student.state_dict(), out_path)
            logging.info("  Wrote outcome-phase state_dict (encoder + branch heads; AC50 head pre–Phase 2b): %s", out_path)

        if run_phase2b:
            train_branch_ac50_phase(
                balanced_train_ds,
                val_loader_early,
                student,
                ProtocolConfig,
                balanced_train_df_curve,
                mc_iter,
                h_chem_cache=None if use_random_chemberta else (h_chem_cache if use_cache else None),
                eval_can_use_precomputed_cache=eval_can_use_precomputed_cache,
            )
            if bool(getattr(ProtocolConfig, "BRANCH_SAVE_CHECKPOINTS", True)):
                full_path = rd / f"branch_student_full_mc{mc_iter}.pt"
                head_path = rd / f"branch_ac50_head_mc{mc_iter}.pt"
                torch.save(student.state_dict(), full_path)
                torch.save({"head_ac50": student.head_ac50.state_dict()}, head_path)
                logging.info("  Wrote full student after AC50 head: %s", full_path)
                logging.info("  Wrote AC50 head only (load into same arch after outcome weights): %s", head_path)

        cache_eval = None
        if (
            not use_random_chemberta
            and _branch_can_reuse_frozen_chem_cache(ProtocolConfig)
            and h_chem_cache is not None
            and eval_can_use_precomputed_cache
        ):
            cache_eval = h_chem_cache
        if (
            not use_random_chemberta
            and h_chem_cache is not None
            and cache_eval is None
            and _branch_can_reuse_frozen_chem_cache(ProtocolConfig)
            and not eval_can_use_precomputed_cache
        ):
            logging.info("  Eval: live ChemBERTa forward (encoder changed in Phase 2; precomputed SMILES cache not used).")

        _omit_ac50 = not _branch_ac50_head_trained(ProtocolConfig)
        val_ev = evaluate_protocol_conditioned_outcome_model(
            student,
            val_loader,
            ProtocolConfig,
            "val",
            h_chem_cache=cache_eval,
            activity_threshold=None,
            omit_ac50_pred=_omit_ac50,
        )

        val_rec = None
        if thr_fixed is not None:
            use_t = float(thr_fixed)
            val_score = _score_activity_threshold(use_t, val_ev.p_active, val_ev.activity_true, thr_metric, cfg=ProtocolConfig)
            val_rec = _score_activity_threshold(
                use_t, val_ev.p_active, val_ev.activity_true, "binary_recall_active", cfg=ProtocolConfig
            )
            logging.info(
                f"  Activity threshold: fixed t={use_t:.4f} (val {thr_metric}={val_score:.4f}, val_recall_active={val_rec:.4f})"
            )
        elif thr_tune:
            use_t, val_score = tune_activity_threshold_on_val(
                val_ev.p_active,
                val_ev.activity_true,
                metric=thr_metric,
                step=thr_step,
                fixed=None,
                cfg=ProtocolConfig,
            )
            val_rec = _score_activity_threshold(
                use_t, val_ev.p_active, val_ev.activity_true, "binary_recall_active", cfg=ProtocolConfig
            )
            logging.info(
                f"  Activity threshold: tuned on val t={use_t:.4f} ({thr_metric}={val_score:.4f}, val_recall_active={val_rec:.4f})"
            )
        else:
            use_t = None
            val_score = float("nan")
            logging.info("  Activity threshold: disabled (using argmax / implicit 0.5).")

        if write_iter_outcome_txt:
            thr_path = ProtocolConfig.RESULT_DIR / f"activity_threshold_iter{mc_iter}.json"
            with open(thr_path, "w") as f:
                thr_payload = {
                    "mc_iter": mc_iter,
                    "threshold": use_t,
                    "val_metric": thr_metric,
                    "val_score": val_score if isinstance(val_score, (int, float)) and math.isfinite(val_score) else None,
                }
                if use_t is not None and val_rec is not None:
                    thr_payload["val_recall_active"] = float(val_rec)
                if str(thr_metric).strip().lower() == "binary_precision_active":
                    thr_payload["min_recall_constraint"] = float(
                        getattr(ProtocolConfig, "BRANCH_ACTIVITY_THRESHOLD_MIN_RECALL", 0.25)
                    )
                if str(thr_metric).strip().lower() == "binary_fbeta_active":
                    thr_payload["fbeta"] = float(getattr(ProtocolConfig, "BRANCH_ACTIVITY_THRESHOLD_FBETA", 0.5))
                json.dump(thr_payload, f, indent=2)

        vp_rep, ap_rep = branch_flat_outcome_and_activity_for_report(val_ev, use_t)

        val_metrics = mc.generate_outcome_classification_report(
            val_ev.outcome_label,
            vp_rep,
            "val",
            ProtocolConfig.RESULT_DIR,
            iteration=mc_iter,
            branch_activity_true=val_ev.activity_true,
            branch_activity_pred=ap_rep,
            branch_mech_true=val_ev.mech_true,
            branch_mech_pred=val_ev.mech_pred,
            branch_is_mech=val_ev.branch_is_mech,
            branch_nonmech_true=val_ev.nonmech_true,
            branch_nonmech_pred=val_ev.nonmech_pred,
            branch_mech_head_three_class=True,
            write_outcome_report_txt=write_iter_outcome_txt,
        )
        val_diag = compute_branch_diagnostic_metrics(
            val_ev.activity_true,
            ap_rep,
            val_ev.p_active,
            val_ev.mech_true,
            val_ev.mech_pred,
            branch_is_mech=val_ev.branch_is_mech,
            nonmech_true=val_ev.nonmech_true,
            nonmech_pred=val_ev.nonmech_pred,
        )
        val_metrics.update(val_diag)
        val_metrics["branch_activity_threshold"] = float(use_t) if use_t is not None else float("nan")
        if write_iter_outcome_txt and getattr(ProtocolConfig, "WRITE_BRANCH_DIAGNOSTICS_TXT", False):
            write_branch_diagnostic_report(
                "val",
                ProtocolConfig.RESULT_DIR,
                mc_iter,
                val_ev.activity_true,
                ap_rep,
                val_ev.p_active,
                val_ev.mech_true,
                val_ev.mech_pred,
                branch_is_mech=val_ev.branch_is_mech,
                nonmech_true=val_ev.nonmech_true,
                nonmech_pred=val_ev.nonmech_pred,
            )
        mc_metrics["val"].append(val_metrics)

        test_ev = evaluate_protocol_conditioned_outcome_model(
            student,
            test_loader,
            ProtocolConfig,
            "test",
            h_chem_cache=cache_eval,
            activity_threshold=use_t,
            omit_ac50_pred=_omit_ac50,
            return_softmax_probs=write_test_pred_csvs,
        )
        tp_rep, ap_rep_test = branch_flat_outcome_and_activity_for_report(test_ev, use_t)
        test_metrics = mc.generate_outcome_classification_report(
            test_ev.outcome_label,
            tp_rep,
            "test",
            ProtocolConfig.RESULT_DIR,
            iteration=mc_iter,
            branch_activity_true=test_ev.activity_true,
            branch_activity_pred=ap_rep_test,
            branch_mech_true=test_ev.mech_true,
            branch_mech_pred=test_ev.mech_pred,
            branch_is_mech=test_ev.branch_is_mech,
            branch_nonmech_true=test_ev.nonmech_true,
            branch_nonmech_pred=test_ev.nonmech_pred,
            branch_mech_head_three_class=True,
            write_outcome_report_txt=write_iter_outcome_txt,
        )
        test_diag = compute_branch_diagnostic_metrics(
            test_ev.activity_true,
            ap_rep_test,
            test_ev.p_active,
            test_ev.mech_true,
            test_ev.mech_pred,
            branch_is_mech=test_ev.branch_is_mech,
            nonmech_true=test_ev.nonmech_true,
            nonmech_pred=test_ev.nonmech_pred,
        )
        test_metrics.update(test_diag)
        test_metrics["branch_activity_threshold"] = float(use_t) if use_t is not None else float("nan")
        if write_iter_outcome_txt and getattr(ProtocolConfig, "WRITE_BRANCH_DIAGNOSTICS_TXT", False):
            write_branch_diagnostic_report(
                "test",
                ProtocolConfig.RESULT_DIR,
                mc_iter,
                test_ev.activity_true,
                ap_rep_test,
                test_ev.p_active,
                test_ev.mech_true,
                test_ev.mech_pred,
                branch_is_mech=test_ev.branch_is_mech,
                nonmech_true=test_ev.nonmech_true,
                nonmech_pred=test_ev.nonmech_pred,
            )
        _append_test_pool_labels(test_label_pool, test_ev, ap_rep_test)
        mc_metrics["test"].append(test_metrics)
        try:
            mc_metrics["test_per_protocol"].append(
                per_protocol_binary_class_metrics(test_ev, protocol_mode_map)
            )
        except Exception:
            logging.exception(
                "Per-protocol 2-class test metrics failed at MC iteration %s; continuing.",
                mc_iter,
            )
            mc_metrics["test_per_protocol"].append({})
        accumulate_test_ac50_mc_rows(test_pred_accum, test_ev)
        if write_test_pred_csvs:
            accumulate_test_branch_prediction_export(accum_mech_test_probs, accum_nonmech_test_probs, test_ev)

        if report_ext_proto_test:
            test_ev_ext = filter_branch_eval_result_by_protocols(
                test_ev,
                external_protocol_names,
                split_name="test_external_protocol",
            )
            test_ext_metrics = metrics_from_branch_eval_result(
                test_ev_ext,
                activity_threshold=use_t,
                result_dir=ProtocolConfig.RESULT_DIR,
                iteration=mc_iter,
                write_outcome_report_txt=False,
            )
            test_ext_metrics["external_protocol_names"] = ",".join(
                str(p).strip() for p in external_protocol_names if str(p).strip()
            )
            mc_metrics["test_external_protocol"].append(test_ext_metrics)
            logging.info(
                f"  Test[ext-proto]: mech3_f1_macro={_m(test_ext_metrics.get('mech3_f1_macro'))} | "
                f"nonmech2_f1={_m(test_ext_metrics.get('nonmech2_f1'))} | "
                f"act acc={_m(test_ext_metrics.get('activity_acc'))} "
                f"AUROC={_m(test_ext_metrics.get('activity_auroc'))} | "
                f"mech3_diag_macro_f1={_m(test_ext_metrics.get('mech_branch_3class_f1_macro'))} "
                f"nonmech_head macro-F1={_m(test_ext_metrics.get('nonmech_branch_2class_f1_macro'))} | "
                f"n_rows={int(test_ext_metrics.get('n_test_rows') or 0)} | "
                f"thr={_m(test_ext_metrics.get('branch_activity_threshold'))}"
            )

        if external_df_this_iter is not None:
            if cache_eval is None and mc_iter == 0:
                logging.info(
                    "  External prediction: live ChemBERTa forward (no reusable precomputed SMILES cache for this iteration)."
                )
            iter_ext_scores = predict_external_branch_one_iter(
                student,
                external_df_this_iter,
                external_protocol_names,
                protocol_to_idx,
                protocol_branch_map,
                protocol_assay_meta,
                ProtocolConfig,
                use_t,
                h_chem_cache=cache_eval,
                accum=external_accum,
                toxprint_by_smiles=toxprint_by_smiles,
                toxprint_dim=toxprint_dim,
                toxprint_key_col=toxprint_key_col,
                protocol_text_lookup=protocol_text_lookup,
                protocol_mode_map=protocol_mode_map,
            )
            if external_labels and iter_ext_scores:
                new_ext_rows = append_external_lopac_iter_metrics(
                    mc_metrics["external_lopac"],
                    mc_iter=mc_iter,
                    iter_scores=iter_ext_scores,
                    labels=external_labels,
                    thresholds=external_eval_thresholds,
                    source="iteration",
                )
                # Log primary threshold (first configured) for both branches.
                t0 = float(external_eval_thresholds[0])
                for branch in ("mechanism", "nonmechanism"):
                    hit = [
                        r
                        for r in new_ext_rows
                        if r["branch"] == branch and abs(float(r["threshold"]) - t0) < 1e-12
                    ]
                    if not hit:
                        continue
                    r0 = hit[0]
                    logging.info(
                        "  External[%s @ P>=%.3g]: AUROC=%s sens=%s spec=%s BA=%s N=%s",
                        branch,
                        t0,
                        _m(r0.get("auroc")),
                        _m(r0.get("sensitivity")),
                        _m(r0.get("specificity")),
                        _m(r0.get("balanced_accuracy")),
                        int(r0.get("N") or 0),
                    )
            # Same cadence as val/test text reports: overwrite ensemble CSVs with
            # running MC mean±sd so far (cheap when EXTERNAL_PROTOCOL_ALLOWLIST is small).
            if write_iter_outcome_txt and external_accum:
                logging.info(
                    "Mid-run external CSV snapshot after MC iter %s/%s "
                    "(BRANCH_ITER_TEXT_REPORT_EVERY; n_mc_contributions = iters so far).",
                    mc_iter + 1,
                    n_mc_total,
                )
                write_external_branch_mc_ensemble_csvs(
                    external_accum,
                    protocol_branch_map,
                    ProtocolConfig.RESULT_DIR,
                    ProtocolConfig.N_MC_ITERATIONS,
                    n_external_chemicals=n_external_chemicals,
                )
                refresh_external_lopac_ensemble_metrics(
                    mc_metrics, external_accum, external_labels, external_eval_thresholds
                )

        if excluded_loader is not None:
            excluded_ev = evaluate_protocol_conditioned_outcome_model(
                student,
                excluded_loader,
                ProtocolConfig,
                "excluded",
                h_chem_cache=cache_eval,
                activity_threshold=use_t,
                omit_ac50_pred=_omit_ac50,
            )
            ep_rep, ap_rep_excl = branch_flat_outcome_and_activity_for_report(excluded_ev, use_t)
            excluded_metrics = mc.generate_outcome_classification_report(
                excluded_ev.outcome_label,
                ep_rep,
                "excluded",
                ProtocolConfig.RESULT_DIR,
                iteration=mc_iter,
                branch_activity_true=excluded_ev.activity_true,
                branch_activity_pred=ap_rep_excl,
                branch_mech_true=excluded_ev.mech_true,
                branch_mech_pred=excluded_ev.mech_pred,
                branch_is_mech=excluded_ev.branch_is_mech,
                branch_nonmech_true=excluded_ev.nonmech_true,
                branch_nonmech_pred=excluded_ev.nonmech_pred,
                branch_mech_head_three_class=True,
                write_outcome_report_txt=getattr(
                    ProtocolConfig, "BRANCH_WRITE_EXCLUDED_OUTCOME_REPORT_TXT", False
                ),
            )
            excluded_diag = compute_branch_diagnostic_metrics(
                excluded_ev.activity_true,
                ap_rep_excl,
                excluded_ev.p_active,
                excluded_ev.mech_true,
                excluded_ev.mech_pred,
                branch_is_mech=excluded_ev.branch_is_mech,
                nonmech_true=excluded_ev.nonmech_true,
                nonmech_pred=excluded_ev.nonmech_pred,
            )
            excluded_metrics.update(excluded_diag)
            excluded_metrics["branch_activity_threshold"] = float(use_t) if use_t is not None else float("nan")
            if write_iter_outcome_txt and getattr(ProtocolConfig, "WRITE_BRANCH_DIAGNOSTICS_TXT", False):
                write_branch_diagnostic_report(
                    "excluded",
                    ProtocolConfig.RESULT_DIR,
                    mc_iter,
                    excluded_ev.activity_true,
                    ap_rep_excl,
                    excluded_ev.p_active,
                    excluded_ev.mech_true,
                    excluded_ev.mech_pred,
                    branch_is_mech=excluded_ev.branch_is_mech,
                    nonmech_true=excluded_ev.nonmech_true,
                    nonmech_pred=excluded_ev.nonmech_pred,
                )
            mc_metrics["excluded"].append(excluded_metrics)
            xe = _m(excluded_metrics.get("mech3_f1_macro", float("nan")))
            logging.info(
                f"  Excluded (MC-pool holdout): mech3_f1_macro={xe} | "
                f"nonmech2_f1={_m(excluded_metrics.get('nonmech2_f1'))} | "
                f"act acc={_m(excluded_diag['activity_acc'])} AUROC={_m(excluded_diag['activity_auroc'])} | "
                f"n_pairs={len(excluded_ev.smiles)}"
            )

        if dropped_cc2_loader is not None:
            dropped_ev = evaluate_protocol_conditioned_outcome_model(
                student,
                dropped_cc2_loader,
                ProtocolConfig,
                "dropped_cc2",
                h_chem_cache=cache_eval,
                activity_threshold=use_t,
                omit_ac50_pred=_omit_ac50,
                return_softmax_probs=write_test_pred_csvs,
            )
            dp_rep, ap_rep_drop = branch_flat_outcome_and_activity_for_report(dropped_ev, use_t)
            dropped_metrics = mc.generate_outcome_classification_report(
                dropped_ev.outcome_label,
                dp_rep,
                "dropped_cc2",
                ProtocolConfig.RESULT_DIR,
                iteration=mc_iter,
                branch_activity_true=dropped_ev.activity_true,
                branch_activity_pred=ap_rep_drop,
                branch_mech_true=dropped_ev.mech_true,
                branch_mech_pred=dropped_ev.mech_pred,
                branch_is_mech=dropped_ev.branch_is_mech,
                branch_nonmech_true=dropped_ev.nonmech_true,
                branch_nonmech_pred=dropped_ev.nonmech_pred,
                branch_mech_head_three_class=True,
                write_outcome_report_txt=False,
            )
            dropped_diag = compute_branch_diagnostic_metrics(
                dropped_ev.activity_true,
                ap_rep_drop,
                dropped_ev.p_active,
                dropped_ev.mech_true,
                dropped_ev.mech_pred,
                branch_is_mech=dropped_ev.branch_is_mech,
                nonmech_true=dropped_ev.nonmech_true,
                nonmech_pred=dropped_ev.nonmech_pred,
            )
            dropped_metrics.update(dropped_diag)
            dropped_metrics["branch_activity_threshold"] = float(use_t) if use_t is not None else float("nan")
            mc_metrics["dropped_cc2"].append(dropped_metrics)
            if write_test_pred_csvs:
                accumulate_test_branch_prediction_export(
                    accum_mech_dropped_probs, accum_nonmech_dropped_probs, dropped_ev
                )
            xd = _m(dropped_metrics.get("mech3_f1_macro", float("nan")))
            logging.info(
                f"  Dropped CC2 (whitelist holdout): mech3_f1_macro={xd} | "
                f"nonmech2_f1={_m(dropped_metrics.get('nonmech2_f1'))} | "
                f"act acc={_m(dropped_diag['activity_acc'])} AUROC={_m(dropped_diag['activity_auroc'])} | "
                f"n_pairs={len(dropped_ev.smiles)}"
            )

        assert len(test_ev.smiles) == len(set(zip(test_ev.smiles, test_ev.protocol_names))), (
            "Expected test_ev to contain unique (SMILES, Protocol_name) pairs."
        )
        n_te_pairs = len(test_ev.smiles)
        n_te_smiles = balanced_test_df_curve["SMILES"].astype(str).str.strip().nunique()
        mc_test_split_stats.append(
            {
                "mc_iter": mc_iter,
                "seed": int(seed),
                "n_test_rows_pair_level": int(len(balanced_test_df_curve)),
                "n_test_rows_eval": int(len(test_ev.smiles)),
                "n_distinct_chem_protocol_pairs_eval": int(n_te_pairs),
                "n_distinct_test_smiles": int(n_te_smiles),
                "n_test_rows_external_protocol": (
                    int(mc_metrics["test_external_protocol"][-1].get("n_test_rows") or 0)
                    if report_ext_proto_test and mc_metrics.get("test_external_protocol")
                    else None
                ),
            }
        )

        logging.info(
            f"  Val:  mech3_f1_macro={_m(val_metrics.get('mech3_f1_macro'))} | "
            f"nonmech2_f1={_m(val_metrics.get('nonmech2_f1'))} | "
            f"act acc={_m(val_diag['activity_acc'])} AUROC={_m(val_diag['activity_auroc'])} | "
            f"mech3_diag_macro_f1={_m(val_diag.get('mech_branch_3class_f1_macro'))} nonmech_head macro-F1={_m(val_diag.get('nonmech_branch_2class_f1_macro'))} f1(bin)={_m(val_diag.get('nonmech_head_f1_binary'))} | "
            f"thr={_m(val_metrics.get('branch_activity_threshold'))}"
        )
        logging.info(
            f"  Test: mech3_f1_macro={_m(test_metrics.get('mech3_f1_macro'))} | "
            f"nonmech2_f1={_m(test_metrics.get('nonmech2_f1'))} | "
            f"act acc={_m(test_diag['activity_acc'])} AUROC={_m(test_diag['activity_auroc'])} | "
            f"mech3_diag_macro_f1={_m(test_diag.get('mech_branch_3class_f1_macro'))} nonmech_head macro-F1={_m(test_diag.get('nonmech_branch_2class_f1_macro'))} f1(bin)={_m(test_diag.get('nonmech_head_f1_binary'))} | "
            f"thr={_m(test_metrics.get('branch_activity_threshold'))}"
        )

        # Same cadence as mid-run external CSVs: overwrite summary with mean±sd over iters so far
        # so a mid-run crash (e.g. EMFILE) still leaves usable branch_mc_summary.*.
        if write_iter_outcome_txt:
            logging.info(
                "Mid-run branch_mc_summary snapshot after MC iter %s/%s "
                "(BRANCH_ITER_TEXT_REPORT_EVERY; N = iters completed so far).",
                mc_iter + 1,
                n_mc_total,
            )
            if external_labels and external_accum:
                refresh_external_lopac_ensemble_metrics(
                    mc_metrics, external_accum, external_labels, external_eval_thresholds
                )
            log_and_save_branch_mc_summary(mc_metrics, ProtocolConfig.RESULT_DIR)

        if not is_mc_shard_run:
            if external_labels and external_accum:
                refresh_external_lopac_ensemble_metrics(
                    mc_metrics, external_accum, external_labels, external_eval_thresholds
                )
            archive_mc_prediction_snapshot(
                ProtocolConfig.RESULT_DIR,
                mc_iter + 1,
                mc_metrics=mc_metrics,
                accum_mech_test=accum_mech_test_probs,
                accum_nonmech_test=accum_nonmech_test_probs,
                write_test_pred_csvs=write_test_pred_csvs,
                external_accum=external_accum if external_df_base is not None else None,
                protocol_branch_map=protocol_branch_map,
                n_mc_iterations_config=int(ProtocolConfig.N_MC_ITERATIONS),
                n_external_chemicals=n_external_chemicals,
            )

        run_emb = embedding_after_mc or bool(getattr(ProtocolConfig, "BRANCH_RUN_EMBEDDING_AFTER_MC", False))
        if run_emb and int(mc_iter) == n_mc_total - 1 and mc_iter in range(mc_range_start, mc_range_end):
            emb_methods = tuple(
                m.strip().lower()
                for m in str(getattr(ProtocolConfig, "BRANCH_EMBEDDING_METHODS", "umap,tsne")).split(",")
                if m.strip()
            )
            if not emb_methods:
                emb_methods = ("tsne",)
            eviz = str(getattr(ProtocolConfig, "BRANCH_EMBEDDING_VIZ_SPLIT", "val"))
            if eviz not in ("train", "val", "test"):
                eviz = "val"
            mxv = int(getattr(ProtocolConfig, "BRANCH_EMBEDDING_MAX_VIZ", 8000))
            emb_dir = Path(ProtocolConfig.RESULT_DIR) / str(
                getattr(ProtocolConfig, "BRANCH_EMBEDDING_AFTER_MC_SUBDIR", "embedding_quality_after_mc")
            )
            logging.info(
                "Post-training embedding quality (in-memory student, last MC iter) -> %s (viz_split=%s)",
                emb_dir,
                eviz,
            )
            _run_embedding_quality_pipeline(
                student,
                balanced_train_df_curve,
                balanced_val_df_curve,
                balanced_test_df_curve,
                teacher_cls_df,
                protocol_to_idx,
                assay_metadata_vocabs,
                ProtocolConfig,
                h_chem_cache,
                viz_split=eviz,
                embedding_output_dir=str(emb_dir),
                max_viz=mxv,
                embedding_methods=emb_methods,
                mc_iter_for_split=int(mc_iter),
                seed_split=int(seed),
                weights_label=f"in_memory_mc_iter_{mc_iter}",
                toxprint_by_smiles=toxprint_by_smiles,
                toxprint_dim=toxprint_dim,
                toxprint_key_col=toxprint_key_col,
            )

        _release_branch_dataloaders(val_loader, val_loader_early, test_loader)
        del student
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if excluded_loader is not None:
        _release_branch_dataloaders(excluded_loader)
    if dropped_cc2_loader is not None:
        _release_branch_dataloaders(dropped_cc2_loader)

    if is_mc_shard_run:
        save_branch_mc_shard_state(
            ProtocolConfig.RESULT_DIR,
            mc_iter_start=mc_range_start,
            mc_iter_end=mc_range_end,
            n_mc_iterations_config=n_mc_total,
            seed=int(ProtocolConfig.SEED),
            mc_metrics=mc_metrics,
            mc_test_split_stats=mc_test_split_stats,
            accum_mech_test_probs=accum_mech_test_probs,
            accum_nonmech_test_probs=accum_nonmech_test_probs,
            accum_mech_dropped_probs=accum_mech_dropped_probs if dropped_cc2_loader is not None else None,
            accum_nonmech_dropped_probs=accum_nonmech_dropped_probs if dropped_cc2_loader is not None else None,
            test_pred_accum=test_pred_accum,
            external_accum=external_accum if external_df_base is not None else None,
            protocol_branch_map=protocol_branch_map,
            n_external_chemicals=n_external_chemicals,
        )
        logging.info(
            "Shard run finished (%s iters). Skipping merged summary/ensemble CSVs here — "
            "run merge_branch_mc_shards.py when all shards complete.",
            n_mc_this_run,
        )
        logging.info("Branch MC shard training finished.")
        return

    write_test_mc_pooled_classification_report(
        ProtocolConfig.RESULT_DIR,
        test_label_pool,
        single_protocol=single_protocol,
        n_mc=n_mc_this_run,
    )

    if write_test_pred_csvs:
        write_branch_test_prediction_mc_csvs(
            accum_mech_test_probs, accum_nonmech_test_probs, ProtocolConfig.RESULT_DIR
        )
        if dropped_cc2_loader is not None and (
            len(accum_mech_dropped_probs) > 0 or len(accum_nonmech_dropped_probs) > 0
        ):
            write_branch_test_prediction_mc_csvs(
                accum_mech_dropped_probs,
                accum_nonmech_dropped_probs,
                ProtocolConfig.RESULT_DIR,
                mechanism_filename="branch_dropped_cc2_predictions_mechanism_mc_ensemble.csv",
                nonmechanism_filename="branch_dropped_cc2_predictions_nonmechanism_mc_ensemble.csv",
                log_label="dropped_cc2 (whitelist holdout)",
            )
    else:
        logging.info("BRANCH_WRITE_TEST_PREDICTION_CSVS=False: skipping mechanism/nonmechanism test prediction CSVs.")
    logging.info(
        "MC test: AC50 correlation files (when AC50 head is trained) use per-iteration operational/oracle accum."
    )
    if external_df_base is not None and n_external_chemicals > 0 and external_accum:
        write_external_branch_mc_ensemble_csvs(
            external_accum,
            protocol_branch_map,
            ProtocolConfig.RESULT_DIR,
            ProtocolConfig.N_MC_ITERATIONS,
            n_external_chemicals=n_external_chemicals,
        )
        if external_labels:
            refresh_external_lopac_ensemble_metrics(
                mc_metrics, external_accum, external_labels, external_eval_thresholds
            )
            for r0 in mc_metrics.get("external_lopac_ensemble") or []:
                logging.info(
                    "  External ensemble[%s @ P>=%.3g]: AUROC=%s sens=%s spec=%s BA=%s N=%s",
                    r0["branch"],
                    float(r0["threshold"]),
                    _m(r0.get("auroc")),
                    _m(r0.get("sensitivity")),
                    _m(r0.get("specificity")),
                    _m(r0.get("balanced_accuracy")),
                    int(r0.get("N") or 0),
                )
    elif external_df_base is not None:
        logging.info("External CSVs skipped (empty accum after MC).")
    if mc_test_split_stats:
        split_df = pd.DataFrame(mc_test_split_stats)
        split_path = ProtocolConfig.RESULT_DIR / "branch_mc_test_sets_per_iter.csv"
        split_df.to_csv(split_path, index=False)
        logging.info(
            "Wrote per-iteration test split stats: %s (test rows eval min=%s max=%s; distinct chem×protocol pairs min=%s max=%s).",
            split_path,
            int(split_df["n_test_rows_eval"].min()),
            int(split_df["n_test_rows_eval"].max()),
            int(split_df["n_distinct_chem_protocol_pairs_eval"].min()),
            int(split_df["n_distinct_chem_protocol_pairs_eval"].max()),
        )
    if test_pred_accum:
        n_app = [len(rec["y_true"]) for rec in test_pred_accum.values()]
        logging.info(
            "Ensemble MC appearances per (SMILES, Protocol): min=%d max=%d mean=%.4f (configured N_MC=%d). "
            "Counts < N_MC indicate that pair was not in the test split every iteration.",
            int(np.min(n_app)),
            int(np.max(n_app)),
            float(np.mean(n_app)),
            int(ProtocolConfig.N_MC_ITERATIONS),
        )
    if _branch_ac50_head_trained(ProtocolConfig):
        save_ac50_correlation_by_chemical_and_protocol(
            test_pred_accum,
            ProtocolConfig.RESULT_DIR,
            true_active_only=True,
            min_pairs_group=int(getattr(ProtocolConfig, "BRANCH_AC50_CORR_MIN_PAIRS", 5)),
        )
    else:
        logging.info(
            "Skipping AC50 correlation / long-pair exports (BRANCH_AC50 does not train the AC50 head)."
        )
    log_and_save_branch_mc_summary(mc_metrics, ProtocolConfig.RESULT_DIR)
    every_snap = int(getattr(ProtocolConfig, "BRANCH_PREDICTION_SNAPSHOT_EVERY", 50))
    if every_snap > 0 and (n_mc_this_run % every_snap != 0):
        archive_mc_prediction_snapshot(
            ProtocolConfig.RESULT_DIR,
            n_mc_this_run,
            mc_metrics=mc_metrics,
            accum_mech_test=accum_mech_test_probs,
            accum_nonmech_test=accum_nonmech_test_probs,
            write_test_pred_csvs=write_test_pred_csvs,
            external_accum=external_accum if external_df_base is not None else None,
            protocol_branch_map=protocol_branch_map,
            n_mc_iterations_config=int(ProtocolConfig.N_MC_ITERATIONS),
            n_external_chemicals=n_external_chemicals,
            force=True,
        )
    logging.info("Branch MC training finished.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Branch MC student runner. Use --output-dir for separate result roots per job.",
        epilog=(
            "Phase 1: --phase1-dr-teacher (Chem+DR/CLS: bi|mean|cls|fusion|none) and/or "
            "--phase1-chem-biolink-teacher (Chem×BioLinkBERT, no DR). "
            "Production chem_text: --phase2-student-mode chem_text --phase1-distill-off."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    core = ap.add_argument_group("core")
    p1 = ap.add_argument_group("phase 1 distillation (optional)")
    p2 = ap.add_argument_group("phase 2 student")
    p1_distill = p1.add_mutually_exclusive_group()
    p1_distill.add_argument(
        "--phase1-distill-on",
        action="store_true",
        dest="phase1_distill_on",
        help=(
            "Enable Phase 1 embedding distillation (primary --phase1-dr-teacher and/or "
            "--phase1-chem-biolink-teacher). Applies to any --phase2-student-mode."
        ),
    )
    p1_distill.add_argument(
        "--phase1-distill-off",
        action="store_true",
        dest="phase1_distill_off",
        help=(
            "Skip all Phase 1 distillation (ProtocolConfig.PHASE1_DISTILLATION=False). "
            "Default in config; preferred for chem_text Phase-2-only production."
        ),
    )
    p1.add_argument(
        "--phase1-dr-teacher",
        type=_parse_cli_phase1_dr_teacher,
        default=None,
        dest="phase1_dr_teacher",
        metavar="TYPE",
        help=_PHASE1_DR_TEACHER_HELP,
    )
    p1.add_argument(
        "--phase1-teacher",
        type=_parse_cli_phase1_dr_teacher,
        default=None,
        dest="phase1_teacher_deprecated",
        metavar="TYPE",
        help="Deprecated alias for --phase1-dr-teacher.",
    )
    p1.add_argument(
        "--teacher",
        type=_parse_cli_phase1_dr_teacher,
        default=None,
        dest="teacher_deprecated",
        help="Deprecated alias for --phase1-dr-teacher.",
    )
    core.add_argument(
        "--output-dir",
        "-o",
        type=str,
        default=None,
        metavar="DIR",
        help="Result directory for this run (logs, checkpoints, reports). Always sets RESULT_DIR; "
        "overrides config.py default and ignores --set RESULT_DIR=... when both are given.",
    )
    core.add_argument(
        "--teacher-result-base",
        type=str,
        default=None,
        metavar="DIR",
        help="ProtocolConfig.TEACHER_RESULT_BASE: parent of bi_teacher/, fusion_teacher/, … (default from config.py).",
    )
    core.add_argument(
        "--assay-backbone-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="ProtocolConfig.ASSAY_BACKBONE_DIR (PKLs/splits.pk, backbone checkpoints). Embeddings default <DIR>/embeddings unless --assay-embeddings-dir.",
    )
    core.add_argument(
        "--assay-embeddings-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="ProtocolConfig.ASSAY_EMBEDDINGS_DIR (chem_table.csv, assay_cls pkl, backbone logits caches).",
    )
    core.add_argument(
        "--cc2-use",
        dest="cc2_use",
        choices=["strict", "loose"],
        default=None,
        help="ProtocolConfig.USE_CC2 + sync model/mc ALLOWED_CURVE_CLASS2 (strict vs loose whitelist).",
    )
    p2.add_argument(
        "--phase2-student-mode",
        type=_parse_cli_branch_structure_mode,
        default=None,
        dest="phase2_student_mode",
        metavar="MODE",
        help=(
            "Phase 2 / deploy student (ProtocolConfig.BRANCH_STRUCTURE_MODE): chemberta | toxprint | both "
            "(ChemBERTa+ToxPrint; recommended if ToxPrint helps) | both_morgan (experimental; adds Morgan) | "
            "chem_text (ChemBERTa×protocol-text fusion). Applied after --set."
        ),
    )
    p2.add_argument(
        "--branch-structure-mode",
        type=_parse_cli_branch_structure_mode,
        default=None,
        dest="branch_structure_mode_deprecated",
        metavar="MODE",
        help="Deprecated alias for --phase2-student-mode.",
    )
    p2.add_argument(
        "--phase1-cls-fusion",
        type=str,
        default=None,
        dest="phase1_cls_fusion",
        metavar="MODE",
        help=(
            "Phase 1 CLS teacher (ProtocolConfig.PHASE1_CLS_FUSION): "
            "auto (default) | scalar_mix | film | concat. "
            "film = assay CLS modulates ChemBERTa. concat = Linear on chem⊕assay CLS. "
            "scalar_mix = w·chem+(1-w)·assay CLS. "
            "auto follows --branch-feature-fusion film, else scalar_mix/concat flags. "
            "Applied after --set."
        ),
    )
    p2.add_argument(
        "--branch-feature-fusion",
        type=str,
        default=None,
        dest="branch_feature_fusion",
        metavar="MODE",
        help=(
            "How BranchMeanPoolStudent combines ChemBERTa/ToxPrint streams "
            "Phase 2 student only (ProtocolConfig.BRANCH_FEATURE_FUSION): concat (default) | film. "
            "film = ToxPrint modulates projected ChemBERTa. Protocol side stays concat. "
            "Phase 1 is --phase1-cls-fusion. If that flag is omitted and PHASE1_CLS_FUSION=auto, "
            "film still selects the FiLM Phase 1 teacher. No effect for chem_text. Applied after --set."
        ),
    )
    core.add_argument(
        "--use-random-chemberta",
        action="store_true",
        default=None,
        help=(
            "Set ProtocolConfig.USE_RANDOM_CHEMBERTA=True (random ChemBERTa init for backbone ablations). "
            "Applied after --set, so it overrides --set USE_RANDOM_CHEMBERTA=... when both are passed."
        ),
    )
    p1.add_argument(
        "--mse-alpha",
        type=float,
        default=None,
        metavar="ALPHA",
        help=(
            "Override ProtocolConfig.PHASE1_DISTILL_MSE_ALPHA for Phase 1 (cosine + ALPHA * MSE on z_student vs teacher "
            "when PHASE1_DISTILL_LOSS=cosine_plus_mse). Applied after --set."
        ),
    )
    p2.add_argument(
        "--branch-phase2-early-stop-metric",
        type=str,
        default=None,
        metavar="METRIC",
        help=(
            "Override ProtocolConfig.BRANCH_PHASE2_EARLY_STOP_METRIC: "
            "loss | auto | macro_f1 | mech_ag_ant_f1 | nonmech2_f1. "
            "auto picks nonmech2_f1 for non-mechanism Mode pools and mech_ag_ant_f1 for mechanism "
            "(support-aware: agonist-only or antagonist-only OK). Applied after --set."
        ),
    )
    p1.add_argument(
        "--phase1-teacher-mech-ag-ant-f1-min",
        type=float,
        default=None,
        metavar="F1",
        help=(
            "Override ProtocolConfig.PHASE1_TEACHER_MECH_AG_ANT_F1_MIN (e.g. 0.9): sacrifice floor. "
            "Freeze co-adapt teacher when val mech ag+ant F1 ≤ F1 (after peak was above F1) and "
            "epoch ≥ freeze-min-epochs. Also auto-enables co-adapt when set and TEACHER_TYPE=cls."
        ),
    )
    p1.add_argument(
        "--phase1-teacher-freeze-min-epochs",
        type=int,
        default=None,
        metavar="N",
        help="Override ProtocolConfig.PHASE1_TEACHER_FREEZE_MIN_EPOCHS (default 5). Earliest epoch for F1-floor freeze.",
    )
    p1.add_argument(
        "--phase1-fixed-teacher-epochs",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Override ProtocolConfig.PHASE1_FIXED_TEACHER_EPOCHS (default 0). "
            "First N Phase 1 epochs: fixed teacher, student-only distill; then co-adapt."
        ),
    )
    p1.add_argument(
        "--phase1-co-adapt-teacher",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Override ProtocolConfig.PHASE1_CO_ADAPT_TEACHER: live trainable CLS-concat teacher in Phase 1 "
            "(no static embedding cache). Requires TEACHER_TYPE=cls. Applied after --set."
        ),
    )
    p1.add_argument(
        "--branch-curve-distill",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Phase 1 only (chemberta/toxprint/both students): extra loss matching student pseudo-DR tokens to "
            "true dr_tokens. Off for chem_text. --no-branch-curve-distill disables."
        ),
    )
    p1.add_argument(
        "--branch-curve-tok-distill-weight",
        type=float,
        default=None,
        metavar="W",
        help=(
            "Override ProtocolConfig.BRANCH_CURVE_TOK_DISTILL_WEIGHT. Applied after --set. "
            "No effect if BRANCH_CURVE_DISTILL is false."
        ),
    )
    p1.add_argument(
        "--phase1-chem-biolink-teacher",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="phase1_chem_biolink_teacher",
        help=(
            "Phase 1 (non-chem_text): z-distill toward offline ChemBERTa×BioLinkBERT fusion — no DR tokens, "
            "no DR/CLS. Ablation: --phase1-dr-teacher none --phase1-chem-biolink-teacher. "
            "No effect when phase2-student-mode=chem_text."
        ),
    )
    p1.add_argument(
        "--phase1-chem-protocol-teacher",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="phase1_chem_protocol_teacher_deprecated",
        help="Deprecated alias for --phase1-chem-biolink-teacher.",
    )
    p1.add_argument(
        "--branch-use-text-teacher",
        action=argparse.BooleanOptionalAction,
        default=None,
        dest="branch_use_text_teacher_deprecated",
        help="Deprecated alias for --phase1-chem-biolink-teacher.",
    )
    p1.add_argument(
        "--branch-text-teacher-weight",
        type=float,
        default=None,
        metavar="W",
        help=(
            "Override ProtocolConfig.BRANCH_TEXT_TEACHER_WEIGHT (default 1.0 = equal weight with the DR-side teacher). "
            "Applied after --set. No effect if PHASE1_CHEM_BIOLINK_TEACHER is false."
        ),
    )
    ap.add_argument(
        "--branch-text-teacher-tokens-path",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Override ProtocolConfig.BRANCH_TEXT_TEACHER_TOKENS_PATH (offline-built .pt with per-protocol "
            "text-encoder token grids). Applied after --set."
        ),
    )
    ap.add_argument(
        "--bi-teacher-cache",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Precomputed DR/bi teacher embedding cache (.pkl from distill_stadalone Phase D2). "
            "Takes precedence over --bi-teacher-weights. Requires --phase1-dr-teacher bi for DR-token teachers."
        ),
    )
    ap.add_argument(
        "--text-teacher-cache",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Precomputed text-teacher embedding cache (.pkl from distill_stadalone Phase D2T). "
            "Takes precedence over --text-teacher-weights."
        ),
    )
    ap.add_argument(
        "--bi-teacher-weights",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Trained bi (DR) cross-attn state dict (e.g. bi_teacher_trained.pt from distill_stadalone). "
            "MC builds the embedding cache once at startup. Implies --phase1-dr-teacher bi."
        ),
    )
    ap.add_argument(
        "--text-teacher-weights",
        type=str,
        default=None,
        metavar="PATH",
        help=(
            "Trained text fusion state dict (e.g. text_teacher_trained.pt from distill_stadalone). "
            "MC builds the text embedding cache once at startup (still needs protocol text .pt)."
        ),
    )
    ap.add_argument(
        "--protocol",
        type=str,
        default=None,
        metavar="PROTOCOL_NAME",
        dest="single_protocol",
        help=(
            "Train MC pool on a single Protocol_name (real Tox21 assay or a pseudo-protocol). "
            "Filters train/val/test and external scoring to this protocol. "
            "For an on-the-fly union pool, also pass --union-protocols / BRANCH_UNION_PROTOCOLS "
            "(pseudo name = this --protocol). Offline pickles still work via BRANCH_CUSTOM_POOL_PATH. "
            "Overrides --set BRANCH_SINGLE_PROTOCOL."
        ),
    )
    ap.add_argument(
        "--union-protocols",
        type=str,
        default=None,
        metavar="P1,P2,...",
        help=(
            "Comma-separated source Protocol_name list. Rebuilds a chemical-level union pool "
            "in memory each run (active=OR; average embeddings over active assays only). "
            "Requires --protocol as the fresh pseudo-protocol name. Overrides "
            "--set BRANCH_UNION_PROTOCOLS. Mutually exclusive with BRANCH_CUSTOM_POOL_PATH."
        ),
    )
    ap.add_argument(
        "--external-protocol",
        type=str,
        default=None,
        metavar="PROTOCOL[,PROTOCOL...]",
        help=(
            "Restrict external chemical inference to this Protocol_name (or comma-separated list). "
            "Also specializes Phase 2 / live-teacher CE: all-mech Modes → mech loss only; "
            "all non-mech → non-mech loss only; mixed/full panel → both. "
            "Training pool stays pan-protocol unless --protocol / --union-protocols is set. "
            "Overrides --set EXTERNAL_PROTOCOL_ALLOWLIST. Requires --evaluate-external-chemical."
        ),
    )
    ap.add_argument(
        "--evaluate-external-chemical",
        action="store_true",
        default=False,
        help=(
            "Enable external chemical prediction: load EXTERNAL_DATA_PATH, per-MC external preds, include external "
            "SMILES in the ChemBERTa cache when applicable. Default: off. Not configurable via config.py or --set "
            "(--set BRANCH_ENABLE_EXTERNAL is rejected)."
        ),
    )
    mc_shard = ap.add_argument_group("MC sharding (parallel GPUs)")
    mc_shard.add_argument(
        "--mc-parallel-gpus",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Run MC iterations on N GPUs in parallel (subprocess per GPU, auto-merge into --output-dir). "
            "Each MC iter remains independent (own train/val/test split). Requires --output-dir. "
            "Works with --evaluate-external-chemical (external Welford accumulators merged like Tox21 test CSVs). "
            "Do not combine with --mc-shard-index or --mc-iter-start/end."
        ),
    )
    mc_shard.add_argument(
        "--mc-parallel-gpu-ids",
        type=str,
        default=None,
        metavar="IDS",
        help=(
            "Comma-separated physical GPU ids for each shard (default 0,1,...,N-1). "
            "Count must match --mc-parallel-gpus. Example: 1,3,0,2 if GPUs 0/2 are busy."
        ),
    )
    mc_shard.add_argument(
        "--mc-shard-index",
        type=int,
        default=None,
        metavar="I",
        help="Shard index 0..N-1 with --mc-num-shards (e.g. 4 GPUs → --mc-num-shards 4 and index 0..3).",
    )
    mc_shard.add_argument(
        "--mc-num-shards",
        type=int,
        default=None,
        metavar="N",
        help="Split N_MC_ITERATIONS into N contiguous shards (sizes differ by at most 1).",
    )
    mc_shard.add_argument(
        "--mc-iter-start",
        type=int,
        default=None,
        metavar="I",
        help="Manual shard: first global MC iter (inclusive). Requires --mc-iter-end. Do not combine with --mc-shard-index.",
    )
    mc_shard.add_argument(
        "--mc-iter-end",
        type=int,
        default=None,
        metavar="I",
        help="Manual shard: end global MC iter (exclusive). Default with no shard flags: N_MC_ITERATIONS.",
    )
    ap.add_argument(
        "--set",
        dest="config_pairs",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override ProtocolConfig.KEY=VALUE (repeatable). Paths for *_DIR/*_PATH/RESULT_DIR. "
        "RESULT_DIR overrides are ignored when --output-dir is set.",
    )
    ap.add_argument(
        "--embedding-analysis",
        action="store_true",
        help="UMAP/t-SNE plots + linear probes on z_student / z_mech (requires --checkpoint).",
    )
    ap.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        metavar="PATH",
        help="Student .pt state dict for --embedding-analysis (e.g. branch_student_full_mc0.pt).",
    )
    ap.add_argument(
        "--embedding-split",
        choices=["train", "val", "test"],
        default="val",
        help="Which MC-balanced split to use for UMAP/t-SNE plots. Linear probes always fit on train, evaluate on val+test.",
    )
    ap.add_argument(
        "--mc-iter-for-split",
        type=int,
        default=0,
        help="Balancing seed = SEED + this (match training MC iteration k).",
    )
    ap.add_argument(
        "--embedding-output-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="Override output folder for embedding plots/JSON (default: RESULT_DIR/embedding_quality).",
    )
    ap.add_argument(
        "--embedding-max-viz",
        type=int,
        default=8000,
        help="Max rows for 2D plots (stratified subsample).",
    )
    ap.add_argument(
        "--embedding-methods",
        type=str,
        default="umap,tsne",
        help="Comma-separated: umap, tsne (UMAP skipped if umap-learn not installed).",
    )
    ap.add_argument(
        "--embedding-after-mc",
        action="store_true",
        help=(
            "After training, on the last MC iteration run embedding quality (linear probes + UMAP/t-SNE) on the "
            "in-memory student. No --checkpoint or BRANCH_SAVE_CHECKPOINTS needed. Mutually exclusive with --embedding-analysis."
        ),
    )
    a = ap.parse_args()
    _p1_chem_biolink_legacy = [
        x
        for x in (
            a.phase1_chem_protocol_teacher_deprecated,
            a.branch_use_text_teacher_deprecated,
        )
        if x is not None
    ]
    if a.phase1_chem_biolink_teacher is not None and _p1_chem_biolink_legacy:
        ap.error(
            "Pass only one of --phase1-chem-biolink-teacher and deprecated "
            "--phase1-chem-protocol-teacher / --branch-use-text-teacher."
        )
    if a.phase1_chem_protocol_teacher_deprecated is not None:
        warnings.warn(
            "CLI: --phase1-chem-protocol-teacher is deprecated; use --phase1-chem-biolink-teacher.",
            DeprecationWarning,
            stacklevel=2,
        )
        a.phase1_chem_biolink_teacher = a.phase1_chem_protocol_teacher_deprecated
    elif a.branch_use_text_teacher_deprecated is not None:
        warnings.warn(
            "CLI: --branch-use-text-teacher is deprecated; use --phase1-chem-biolink-teacher.",
            DeprecationWarning,
            stacklevel=2,
        )
        a.phase1_chem_biolink_teacher = a.branch_use_text_teacher_deprecated
    if a.phase1_distill_on:
        phase1_distillation_cli = True
    elif a.phase1_distill_off:
        phase1_distillation_cli = False
    else:
        phase1_distillation_cli = None
    phase1_dr_teacher = _resolve_phase1_dr_teacher_cli(a, ap)
    phase2_student_mode = _resolve_phase2_student_mode_cli(a, ap)
    _curve_tok_w = a.branch_curve_tok_distill_weight
    if a.branch_curve_distill is True and _curve_tok_w is None:
        _curve_tok_w = 0.2
    if a.embedding_analysis and a.embedding_after_mc:
        ap.error("Use either --embedding-analysis or --embedding-after-mc, not both.")
    if a.mc_parallel_gpus is not None and int(a.mc_parallel_gpus) > 1:
        if os.environ.get(BRANCH_MC_SHARD_WORKER_ENV) == "1":
            pass  # child shard worker — run main() below
        elif a.embedding_analysis:
            ap.error("--mc-parallel-gpus is not supported with --embedding-analysis.")
        elif a.mc_shard_index is not None or a.mc_iter_start is not None:
            ap.error("--mc-parallel-gpus cannot be combined with --mc-shard-index or --mc-iter-start/end.")
        elif not a.output_dir:
            ap.error("--mc-parallel-gpus requires --output-dir (merged results written there).")
        else:
            gpu_ids = None
            if a.mc_parallel_gpu_ids:
                gpu_ids = [int(x.strip()) for x in str(a.mc_parallel_gpu_ids).split(",") if x.strip()]
            run_branch_mc_parallel_orchestrator(
                n_gpus=int(a.mc_parallel_gpus),
                output_dir=Path(a.output_dir).expanduser().resolve(),
                argv=sys.argv[1:],
                gpu_ids=gpu_ids,
            )
            raise SystemExit(0)
    if a.embedding_analysis:
        if not a.checkpoint:
            ap.error("--embedding-analysis requires --checkpoint")
        methods = tuple(m.strip().lower() for m in a.embedding_methods.split(",") if m.strip())
        if not methods:
            methods = ("tsne",)
        main_embedding_analysis(
            checkpoint=a.checkpoint,
            viz_split=a.embedding_split,
            mc_iter_for_split=a.mc_iter_for_split,
            teacher_type=phase1_dr_teacher,
            output_dir=a.output_dir,
            config_overrides=a.config_pairs or None,
            embedding_output_dir=a.embedding_output_dir,
            max_viz=a.embedding_max_viz,
            embedding_methods=methods,
            teacher_result_base=a.teacher_result_base,
            assay_backbone_dir=a.assay_backbone_dir,
            assay_embeddings_dir=a.assay_embeddings_dir,
            cc2_use=a.cc2_use,
            branch_structure_mode=phase2_student_mode,
            feature_fusion=a.branch_feature_fusion,
            use_random_chemberta=a.use_random_chemberta,
        )
    else:
        main(
            teacher_type=phase1_dr_teacher,
            output_dir=a.output_dir,
            config_overrides=a.config_pairs or None,
            embedding_after_mc=bool(a.embedding_after_mc),
            teacher_result_base=a.teacher_result_base,
            assay_backbone_dir=a.assay_backbone_dir,
            assay_embeddings_dir=a.assay_embeddings_dir,
            cc2_use=a.cc2_use,
            branch_structure_mode=phase2_student_mode,
            feature_fusion=a.branch_feature_fusion,
            phase1_cls_fusion=a.phase1_cls_fusion,
            use_random_chemberta=a.use_random_chemberta,
            evaluate_external_chemical=a.evaluate_external_chemical,
            mse_alpha=a.mse_alpha,
            branch_phase2_early_stop_metric=a.branch_phase2_early_stop_metric,
            phase1_teacher_mech_ag_ant_f1_min=a.phase1_teacher_mech_ag_ant_f1_min,
            phase1_teacher_freeze_min_epochs=a.phase1_teacher_freeze_min_epochs,
            phase1_fixed_teacher_epochs=a.phase1_fixed_teacher_epochs,
            phase1_co_adapt_teacher=a.phase1_co_adapt_teacher,
            branch_curve_distill=a.branch_curve_distill,
            branch_curve_tok_distill_weight=_curve_tok_w,
            phase1_chem_biolink_teacher=a.phase1_chem_biolink_teacher,
            branch_text_teacher_weight=a.branch_text_teacher_weight,
            branch_text_teacher_tokens_path=a.branch_text_teacher_tokens_path,
            phase1_distillation=phase1_distillation_cli,
            bi_teacher_cache_path=a.bi_teacher_cache,
            text_teacher_cache_path=a.text_teacher_cache,
            bi_teacher_weights_path=a.bi_teacher_weights,
            text_teacher_weights_path=a.text_teacher_weights,
            mc_iter_start=a.mc_iter_start,
            mc_iter_end=a.mc_iter_end,
            mc_shard_index=a.mc_shard_index,
            mc_num_shards=a.mc_num_shards,
            single_protocol=a.single_protocol,
            union_protocols=a.union_protocols,
            external_protocol=a.external_protocol,
        )

