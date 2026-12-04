"""
Unified configuration for protocol-specific model (single-run or MC ensemble).
Teacher types: bi (bidirectional cross-attn C×D cache), fusion (self-attn fusion cache), cls, mean (pooled concat only), none.

Paths default to this package layout::

    GitHub_Tox21mer-S/
      Code/     (this file)
      Data/     (combined.txt, ToxPrint npz, LOPAC CSV/labels)
      Results/  (run outputs; created at runtime)

Override with env vars ``TOX21MER_S_DATA`` and ``TOX21MER_S_RESULTS`` (absolute paths).
Assay backbone (teacher CLS / splits) is **not** shipped here — set ``--assay-backbone-dir``
to a checkout of https://github.com/yuanyuanli66/tox21-assay-backbone (or local extract).

``COMBINED_DATA_PATH`` resolves under ``Data/`` and is not overridable via ``--set``.
ToxPrint policy: train from ``BRANCH_TOXPRINT_FEATURES_PATH``; optional
``EXTERNAL_TOXPRINT_FEATURES_PATH`` merge for external SMILES; generate-on-miss otherwise.

Module-level ``NEW_RESULT_BASE`` / ``ASSAY_*`` mirror ``ProtocolConfig`` after
``apply_teacher_type`` via ``refresh_path_module_aliases()``.
"""
import logging
import os
import torch
from pathlib import Path
from typing import Any, Optional, Tuple, Union

DEFAULT_SEED = 42

_CODE_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _CODE_DIR.parent
_DATA_DIR = Path(os.environ.get("TOX21MER_S_DATA", str(_REPO_ROOT / "Data"))).expanduser().resolve()
_RESULTS_DIR = Path(os.environ.get("TOX21MER_S_RESULTS", str(_REPO_ROOT / "Results"))).expanduser().resolve()

# Canonical replicate-level table (under Data/; not overridable via --set).
COMBINED_DATA_PATH_FIXED = _DATA_DIR / "combined.txt"

NEW_RESULT_BASE = _RESULTS_DIR
ASSAY_BACKBONE_DIR = NEW_RESULT_BASE / "assay_backbone"
ASSAY_EMBEDDINGS_DIR = ASSAY_BACKBONE_DIR / "embeddings"

try:
    from model import Config as BaseConfig

    def set_seed(seed=DEFAULT_SEED, *, deterministic_cuda: bool = True):
        """Seed Python, NumPy, and PyTorch (CPU + all CUDA devices).

        When ``deterministic_cuda`` is True (default), sets ``cudnn.deterministic=True`` and
        ``cudnn.benchmark=False`` so cuDNN picks reproducible algorithms. For full GPU bitwise
        reproducibility you may also need ``CUBLAS_WORKSPACE_CONFIG=:4096:8`` in the environment
        (see PyTorch docs). Set ``deterministic_cuda=False`` to restore cuDNN autotuning (faster, not bitwise-stable).
        """
        import random

        import numpy as np

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_cuda:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    def make_train_dataloader_repro_kwargs(
        base_seed: int,
        num_workers: int,
        *,
        include_generator: bool = True,
    ) -> dict:
        """Kwargs for ``DataLoader`` so shuffled training order is reproducible across runs.

        - With ``shuffle=True``, pass ``generator`` seeded by ``base_seed`` (typically ``SEED + mc_iter``).
        - With ``num_workers > 0``, pass ``worker_init_fn`` so worker processes seed NumPy/random
          (and align with ``torch.initial_seed()`` in each worker, per PyTorch reproducibility notes).
        - For ``DistributedSampler`` (``shuffle=False``), use ``include_generator=False``; only
          ``worker_init_fn`` is added when ``num_workers > 0``.
        """
        import random

        import numpy as np

        out = {}
        if include_generator:
            g = torch.Generator()
            g.manual_seed(int(base_seed) % (2**32))
            out["generator"] = g

        def seed_worker(worker_id):
            worker_seed = (torch.initial_seed() + int(worker_id)) % (2**32)
            np.random.seed(worker_seed)
            random.seed(worker_seed)

        if int(num_workers) > 0:
            out["worker_init_fn"] = seed_worker
        return out

except ImportError:
    class BaseConfig:
        DATA_DIR = _DATA_DIR
        RESULT_DIR = NEW_RESULT_BASE
        DATA_PATH = COMBINED_DATA_PATH_FIXED
        SEED = DEFAULT_SEED

    def set_seed(seed=DEFAULT_SEED, *, deterministic_cuda: bool = True):
        import random

        import numpy as np

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_cuda:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    def make_train_dataloader_repro_kwargs(
        base_seed: int,
        num_workers: int,
        *,
        include_generator: bool = True,
    ) -> dict:
        import random

        import numpy as np

        out = {}
        if include_generator:
            g = torch.Generator()
            g.manual_seed(int(base_seed) % (2**32))
            out["generator"] = g

        def seed_worker(worker_id):
            worker_seed = (torch.initial_seed() + int(worker_id)) % (2**32)
            np.random.seed(worker_seed)
            random.seed(worker_seed)

        if int(num_workers) > 0:
            out["worker_init_fn"] = seed_worker
        return out

# Canonical 4-class outcome order shared by model.py and tox21_mc_protocol_runtime (0=inactive, 1=agonist, 2=antagonist, 3=cytotoxic).
# Teacher CLS, dr_tokens, and backbone outcome logits all use this order for alignment.
OUTCOME_CANONICAL_ORDER = ["inactive", "agonist", "antagonist", "cytotoxic"]

# Subdir per teacher type (under ``ProtocolConfig.TEACHER_RESULT_BASE``)
RESULT_SUBDIRS = {
    "bi": "bi_teacher",
    "fusion": "fusion_teacher",
    "cls": "cls_teacher",
    "mean": "mean_teacher",
    "none": "no_teacher",
}


def refresh_path_module_aliases() -> None:
    """Sync legacy module-level path names with ``ProtocolConfig`` (for tools imported before overrides)."""
    global NEW_RESULT_BASE, ASSAY_BACKBONE_DIR, ASSAY_EMBEDDINGS_DIR
    NEW_RESULT_BASE = Path(ProtocolConfig.TEACHER_RESULT_BASE)
    ASSAY_BACKBONE_DIR = Path(ProtocolConfig.ASSAY_BACKBONE_DIR)
    ASSAY_EMBEDDINGS_DIR = Path(ProtocolConfig.ASSAY_EMBEDDINGS_DIR)


def _sync_assay_embedding_paths(emb_dir: Path) -> None:
    """Set chem/CLS/cache paths from an assay embeddings directory."""
    emb = Path(emb_dir)
    ProtocolConfig.ASSAY_EMBEDDINGS_DIR = emb
    ProtocolConfig.CHEM_TABLE_PATH = emb / "chem_table.csv"
    ProtocolConfig.ASSAY_CLS_PATH = emb / "assay_cls_agg_full.pkl"
    ProtocolConfig.ASSAY_CLS_FOUNDATION_PATH = emb / "assay_cls_agg_foundation.pkl"
    ProtocolConfig.BACKBONE_OUTCOME_LOGITS_CACHE_PATH = emb / "backbone_outcome_logits_agg.pkl"
    ProtocolConfig.BRANCH_TEACHER_LOGITS_CACHE_PATH = emb / "backbone_branch_logits_agg.pkl"
    ProtocolConfig.BRANCH_TEXT_TEACHER_TOKENS_PATH = emb / "text_teacher_protocol_tokens.pt"


def apply_runtime_data_paths(
    *,
    teacher_result_base: Optional[Union[str, Path]] = None,
    assay_backbone_dir: Optional[Union[str, Path]] = None,
    assay_embeddings_dir: Optional[Union[str, Path]] = None,
) -> None:
    """Optional path overrides before ``apply_teacher_type`` (branch runner / CLIs).

    If only ``assay_backbone_dir`` is set, ``ASSAY_EMBEDDINGS_DIR`` defaults to ``<backbone>/embeddings``.
    """
    if teacher_result_base is not None:
        ProtocolConfig.TEACHER_RESULT_BASE = Path(teacher_result_base).expanduser().resolve()
    if assay_backbone_dir is not None:
        ProtocolConfig.ASSAY_BACKBONE_DIR = Path(assay_backbone_dir).expanduser().resolve()
    if assay_embeddings_dir is not None:
        ProtocolConfig.ASSAY_EMBEDDINGS_DIR = Path(assay_embeddings_dir).expanduser().resolve()
    elif assay_backbone_dir is not None:
        ProtocolConfig.ASSAY_EMBEDDINGS_DIR = Path(ProtocolConfig.ASSAY_BACKBONE_DIR) / "embeddings"
    if assay_backbone_dir is not None or assay_embeddings_dir is not None:
        _sync_assay_embedding_paths(ProtocolConfig.ASSAY_EMBEDDINGS_DIR)
    if any(x is not None for x in (teacher_result_base, assay_backbone_dir, assay_embeddings_dir)):
        refresh_path_module_aliases()


def apply_teacher_type(teacher_type: str):
    """Set RESULT_DIR from teacher type and refresh assay embedding file paths.

    Uses ``ProtocolConfig.TEACHER_RESULT_BASE`` and ``ProtocolConfig.ASSAY_EMBEDDINGS_DIR``.
    Call once at startup (e.g. from main_mc or branch runner) after any path overrides.
    """
    if teacher_type not in RESULT_SUBDIRS:
        raise ValueError(f"teacher_type must be one of {list(RESULT_SUBDIRS.keys())}, got {teacher_type!r}")
    ProtocolConfig.TEACHER_TYPE = teacher_type
    ProtocolConfig.RESULT_DIR = Path(ProtocolConfig.TEACHER_RESULT_BASE) / RESULT_SUBDIRS[teacher_type]
    _sync_assay_embedding_paths(ProtocolConfig.ASSAY_EMBEDDINGS_DIR)
    refresh_path_module_aliases()


class ProtocolConfig:
    """Configuration for protocol-specific model. RESULT_DIR set by apply_teacher_type(teacher_type)."""
    TEACHER_TYPE = "bi"

    DATA_DIR = _DATA_DIR
    # Parent of per-teacher result folders (bi_teacher, fusion_teacher, …).
    TEACHER_RESULT_BASE = NEW_RESULT_BASE
    RESULT_DIR = TEACHER_RESULT_BASE / RESULT_SUBDIRS["bi"]
    COMBINED_DATA_PATH = COMBINED_DATA_PATH_FIXED
    ASSAY_BACKBONE_DIR = NEW_RESULT_BASE / "assay_backbone"
    ASSAY_EMBEDDINGS_DIR = ASSAY_BACKBONE_DIR / "embeddings"
    CHEM_TABLE_PATH = ASSAY_EMBEDDINGS_DIR / "chem_table.csv"
    ASSAY_CLS_PATH = ASSAY_EMBEDDINGS_DIR / "assay_cls_agg_full.pkl"
    # CLS+dr_tokens from ``foundation_model.pt`` on full QC (model.py Phase 6); for external / deployment assay forwards.
    ASSAY_CLS_FOUNDATION_PATH = ASSAY_EMBEDDINGS_DIR / "assay_cls_agg_foundation.pkl"
    BACKBONE_OUTCOME_LOGITS_CACHE_PATH = ASSAY_EMBEDDINGS_DIR / "backbone_outcome_logits_agg.pkl"
    BRANCH_TEACHER_LOGITS_CACHE_PATH = ASSAY_EMBEDDINGS_DIR / "backbone_branch_logits_agg.pkl"

    CHEM_MODEL_NAME = "DeepChem/ChemBERTa-77M-MLM"
    FREEZE_CHEMBERTA_DISTILL = True
    FREEZE_CHEMBERTA_OUTCOME = False
    CHEMBERTA_LR = 3e-6
    # When ChemBERTa is trainable, train only the last N transformer encoder layers; 0 = train all layers.
    CHEMBERTA_UNFREEZE_TOP_N = 2    # DEFAULT: 2 to 4
    USE_RANDOM_CHEMBERTA = False
    USE_SHUFFLE_DR_PROTOCOL = False

    GPU_ID = None
    CLS_DIM = 768
    HIDDEN_DIM = 1024
    DROPOUT = 0.15
    MIN_VALID_POINTS = 12

    OUTCOME_EARLY_STOP_METRIC = "loss"  # or "loss"            # DEFAULT, proven
    # Phase 2 val early stopping: None → use ``OUTCOME_EARLY_STOP_METRIC``;
    # "loss" | "auto" | "macro_f1" | "mech_ag_ant_f1" | "nonmech2_f1".
    # auto / single-protocol: non-mech Mode → nonmech2_f1; mech Mode → mech_ag_ant_f1
    # (averages only agonist/antagonist classes present in the pool — agonist-only or antagonist-only OK).
    BRANCH_PHASE2_EARLY_STOP_METRIC = "mech_ag_ant_f1"
    # Phase 1 DR/CLS teacher (CLI ``--phase1-dr-teacher`` → ``TEACHER_TYPE``):
    #   bi     — ChemBERTa token grid × full DR ``dr_tokens`` (cross-attention); this is the main "DR teacher".
    #   mean   — mean-pool(Chem) + mean-pool(DR) concat (no cross-attn; DR baseline / ablation).
    #   cls    — mean-pool Chem + assay CLS. Phase 1 fusion is PHASE1_CLS_FUSION
    #            (scalar_mix | film | concat | auto). auto: FiLM teacher when
    #            BRANCH_FEATURE_FUSION=film, else scalar mix or concat co-adapt.
    #   fusion — self-attention fusion over Chem + DR tokens.
    #   none   — no primary DR/CLS teacher (pair with ``--phase1-chem-biolink-teacher`` for BioLink-only Phase 1).
    # Extra Phase 1 losses (chemberta student only): ``BRANCH_CURVE_DISTILL`` (pseudo-DR vs true dr_tokens),
    # ``PHASE1_CHEM_BIOLINK_TEACHER`` (offline ChemBERTa×BioLinkBERT fusion cache — not used for ``chem_text``).
    # Phase 1 on/off: ``PHASE1_DISTILLATION`` (CLI ``--phase1-distill-on`` / ``--phase1-distill-off``).
    # Legacy: ``PHASE1_CO_ADAPT_TEACHER``.
    PHASE1_CO_ADAPT_TEACHER = False
    # Default for TEACHER_TYPE=cls: learnable w=σ(α) mix (lite CE on teacher heads). Off → fixed Linear cache.
    # Used when PHASE1_CLS_FUSION=auto and BRANCH_FEATURE_FUSION is not film.
    # Ignored when PHASE1_CLS_FUSION is scalar_mix, film, or concat, or PHASE1_CO_ADAPT_TEACHER.
    PHASE1_CLS_SCALAR_MIX = True
    # Phase 1 CLS teacher, independent of Phase 2 when set explicitly.
    #   scalar_mix — z = w·chem + (1-w)·assay CLS
    #   film       — z = proj(FiLM(chem; assay CLS))
    #   concat     — z = proj(concat(chem, assay CLS))
    #   auto       — film if BRANCH_FEATURE_FUSION=film, else scalar_mix / concat from the flags above
    # CLI: --phase1-cls-fusion. --branch-feature-fusion is the Phase 2 student only.
    PHASE1_CLS_FUSION = "auto"
    PHASE1_FIXED_TEACHER_EPOCHS = 0
    PHASE1_TEACHER_BRANCH_CE = True
    PHASE1_TEACHER_BRANCH_CE_WEIGHT = 1.0
    PHASE1_TEACHER_MECH_AG_ANT_F1_MIN = None
    PHASE1_TEACHER_FREEZE_MIN_EPOCHS = 5

    # External DSSTox-style CSV: used only when ``mc_ensemble_branch_*`` is run with ``--evaluate-external-chemical``.
    EXTERNAL_DATA_PATH = DATA_DIR / "tox21_lopac_2016_smiles_external.csv"
    # Branch runner chemistry screen (parse / atoms / MW / heavy atoms / dedup). False keeps every
    # non-empty SMILES row as written in the external CSV.
    EXTERNAL_CHEMISTRY_FILTER = False
    EXTERNAL_FILTER_PARSE = False
    EXTERNAL_FILTER_MW = (50, 500)
    EXTERNAL_FILTER_HEAVY_ATOMS = (8, 45)
    EXTERNAL_FILTER_ALLOWED_ATOMS = ("H", "C", "N", "O", "S", "P", "F", "Cl", "Br", "I")
    # Max cosine similarity of each external SMILES to all Tox21 SMILES in the full MC pool, computed once before MC.
    # After similarity annotation, keep quantile by SIMILARITY_TO_MC_BALANCED_POOL (None = no filter).
    EXTERNAL_SIMILARITY_FILTER = None  # None | "top_25pct" | "top_50pct" | "top_75pct" (off for LOPAC-scale lists)
    # External inference only (training still uses the full teacher protocol set).
    # None / "all" / "none" → score every protocol.
    # "er_agonist_viability" → 3 ER agonist protocols + any protocol whose name contains "viability".
    # Or a comma-separated list of Protocol_name strings (must exist in the teacher CLS table).
    EXTERNAL_PROTOCOL_ALLOWLIST = None
    # Derived at MC startup from EXTERNAL_PROTOCOL_ALLOWLIST / --external-protocol Mode(s):
    # ``both`` | ``mech`` | ``nonmech``. Mech-only external → Phase 2 / live-teacher CE use mech loss only.
    BRANCH_TRAIN_LOSS_BRANCHES = "both"
    # Balance inactive:active separately within each Protocol_name (then pool + SMILES split).
    # Independent of BRANCH_TRAIN_LOSS_BRANCHES (loss masking does not shrink the pan pool).
    BRANCH_PER_PROTOCOL_BALANCE = True
    # If set to a Protocol_name string, MC train/val/test use only that protocol's rows (shared trunk/heads
    # still sized for the full teacher protocol vocab). External inference defaults to the same single protocol.
    # CLI: ``--protocol tox21-er-luc-bg1-4e2-agonist-p2`` (overrides --set).
    BRANCH_SINGLE_PROTOCOL = None
    # In-memory protocol union (rebuild every MC launch; no pool pickle).
    # Comma-separated source Protocol_name list. Requires --protocol / BRANCH_SINGLE_PROTOCOL
    # as the fresh pseudo-protocol name. Mutually exclusive with BRANCH_CUSTOM_POOL_PATH.
    BRANCH_UNION_PROTOCOLS = None
    # Optional Mode override for the union pool (agonist | antagonist | agonist and antagonist).
    BRANCH_UNION_POOL_MODE = None
    # Custom MC pool pickle (one row per chemical×Protocol_name, already branch-labeled).
    # Prefer BRANCH_UNION_PROTOCOLS for on-the-fly pooling. Mutually exclusive with union / single real assay.
    BRANCH_CUSTOM_POOL_PATH = None
    # Optional teacher CLS/dr overlay pickle keyed by (SMILES, Protocol_name); merged into ASSAY_CLS_PATH rows.
    BRANCH_CUSTOM_TEACHER_OVERLAY_PATH = None
    EXTERNAL_CHUNK_SIZE = 5000
    EXTERNAL_BATCH_SIZE = 4096
    # Optional labeled external eval (LOPAC). Directory with:
    #   lopac_predictions_mechanism_branch_thresholded.xlsx
    #   lopac_predictions_nonmechanism_branch_thresholded.xlsx
    # Each file needs DTXSID, PROTOCOL_NAME, Assay Outcome. Labels use collapse_outcome
    # (inconclusive agonist/antagonist → active; bare inconclusive/cytotoxic dropped).
    # When set with --evaluate-external-chemical, each MC iter is scored and mean±SD is
    # written; the MC-averaged ensemble is also scored once at the end.
    EXTERNAL_LABELS_DIR = _DATA_DIR  # LOPAC Ground_truth xlsx files live in Data/
    # Operating points for labeled external metrics (P(active) ≥ t).
    EXTERNAL_EVAL_THRESHOLDS = (0.5,)

    BATCH_SIZE = 4096
    BATCH_SIZE_OUTCOME = 2048
    NUM_WORKERS = 8
    PREFETCH_FACTOR = 4

    LEARNING_RATE = 4e-4
    WEIGHT_DECAY = 1e-4
    MAX_EPOCHS_DISTILL = 25
    MAX_EPOCHS_OUTCOME = 30
    PATIENCE = 8

    USE_AMP = True
    PIN_MEMORY = True
    PERSISTENT_WORKERS = True
    VAL_SUBSET_FRACTION = 1.0
    # None -> RESULT_DIR / "mp_tmp" (branch runner uses a short /tmp symlink to that dir if AF_UNIX path length is exceeded).
    MULTIPROCESSING_TMPDIR = None

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    SEED = 42
    # Passed to ``set_seed``; False restores cuDNN benchmark (faster, less bitwise-stable across runs).
    DETERMINISTIC_CUDA = True

    DDP = False
    LOCAL_RANK = 0
    WORLD_SIZE = 1
    TEACHER_EMBEDDING_CACHE = None

    # ---------------------------------------------------------------------
    # Core knobs (recommended day-to-day tuning surface)
    # ---------------------------------------------------------------------
    N_MC_ITERATIONS = 30  
    INACTIVE_RATIO = 1.0                       # Precision model, fewer false positives cleaner hit list higher confidence shortlist
    BRANCH_USE_ASSAY_METADATA_EMB = False      # DEFAULT. this is slightly better
    # ToxPrint (fixed-length descriptor). Structure z_struct (cls_dim) is fused with protocol side in ``cls_projector``.
    # BRANCH_STRUCTURE_MODE: chemberta | toxprint | both | chem_text
    # BRANCH_FEATURE_FUSION: Phase 2 student only (BranchMeanPoolStudent Chem⊕ToxPrint):
    #   concat — Linear on concatenated streams (default; Chem⊕ToxPrint, z_struct⊕protocol side)
    #   film   — FiLM(Chem; ToxPrint[/Morgan]); protocol side stays concat (z_struct⊕protocol_emb)
    # Phase 1 is PHASE1_CLS_FUSION. auto still selects a FiLM teacher when this is film.
    BRANCH_FEATURE_FUSION = "concat"  # concat | film
    # ChemBERTa SMILES cache built once at startup (frozen encoder):
    #   tokens — full sequence (needed by chem_text / token-level teachers)
    #   mean   — pooled vector only (CLS teacher + mean-pool student, including FiLM)
    # Script: --set CHEMBERTA_EMBEDDING_CACHE=mean
    CHEMBERTA_EMBEDDING_CACHE = "tokens"
    # ``chem_text``: deployable ChemBERTa×protocol-text cross-attn fusion + branch heads (inference: SMILES +
    # protocol text only). Training: Phase 2 branch CE; optional Phase 1 distills fused ``z`` toward
    # ``TEACHER_TYPE`` (``cls`` = assay CLS, ``bi`` = Chem×dr_tokens) from the assay backbone — DR/CLS are
    # teachers only, not deploy inputs. Requires ``BRANCH_TEXT_TEACHER_TOKENS_PATH``.
    # CLI: ``--phase1-distill-on`` / ``--phase1-distill-off`` (any student mode + teacher type).
    PHASE1_DISTILLATION = False  # production chem_text default: Phase-2-only; use --phase1-distill-on to enable
    # ToxPrint for structure modes ``toxprint`` / ``both`` / ``both_morgan``:
    #   • BRANCH_TOXPRINT_FEATURES_PATH — primary table for *all* chemicals (train + external base).
    #     Default: ``.../Model/smiles_toxprint.npz`` next to COMBINED_DATA_PATH. Keep this on the
    #     Tox21/training table; do **not** set it to an external-library shard (DSSTox dump npz).
    #   • EXTERNAL_TOXPRINT_FEATURES_PATH — optional extra cache merged for external SMILES only
    #     (new keys added; primary keys never overwritten). None = no merge.
    #   • Misses: generated on the fly when BRANCH_GENERATE_FINGERPRINTS or mode is toxprint|both|both_morgan
    #     (backend BRANCH_TOXPRINT_GENERATE_BACKEND). file_only → zeros on miss (not recommended).
    BRANCH_TOXPRINT_FEATURES_PATH = _DATA_DIR / "tox21_toxprint.npz"
    EXTERNAL_TOXPRINT_FEATURES_PATH = _DATA_DIR / "LOPAC_smiles_toxprint.npz"
    BRANCH_TOXPRINT_IN_DIM = 729  # raw ToxPrint width (toxprint_proj input; pad/truncate in loader)
    # On-the-fly ToxPrint (``toxprint.py`` / pyCSRML on miss; same as precomputed .npz) and Morgan via ``branch_fingerprints``.
    BRANCH_GENERATE_FINGERPRINTS = False
    BRANCH_TOXPRINT_GENERATE_BACKEND = "auto"  # auto | file_only | pycsrml | rdkit_surrogate
    BRANCH_MORGAN_N_BITS = 2048
    BRANCH_MORGAN_RADIUS = 2
    BRANCH_STRUCTURE_MODE = "chem_text"  # chemberta | toxprint | both | both_morgan (experimental) | chem_text
    # True: collate_branch tokenizes SMILES → batch ``input_ids``/``attention_mask`` (HuggingFace-style keys).
    BRANCH_COLLATE_TOKENIZE_SMILES = False
    # Row id for ToxPrint lookup: must exist on branch curve dfs (e.g. "SMILES", "compound_id", "Tox21_id", "DTXSID").
    # File keys are str(id).strip(); misses → generate-on-miss (or zero if file_only / generate off).
    BRANCH_TOXPRINT_KEY_COLUMN = "SMILES"

    # Phase 1
    PHASE1_DISTILL_LOSS = "cosine_plus_mse"
    PHASE1_DISTILL_MSE_ALPHA = 0.1           # DEFAULT, proven
    BRANCH_CURVE_DISTILL = True              # DEFAULT
    BRANCH_CURVE_POOL_DISTILL_WEIGHT = 1.0   # DEFAULT=0 as it did not help. others: 0.5 or 1.0 
    BRANCH_CURVE_TOK_DISTILL_WEIGHT = 0.20   # DEFAULT

    # Phase 1 Chem×BioLinkBERT teacher: offline fusion per (SMILES, protocol); no DR tokens / no assay CLS.
    # BioLinkBERT encodes protocol description text (``text_teacher_protocol_cache.py``).
    # Ablation (chemberta student): ``--phase1-dr-teacher none --phase1-chem-biolink-teacher`` (DR-free Phase 1).
    # Off for ``chem_text`` (same tokens are Phase 2 student inputs).
    # Off for manuscript Tox21mer-S (CLS / bi distill only; no BioLink Phase 1).
    PHASE1_CHEM_BIOLINK_TEACHER = False
    PHASE1_CHEM_PROTOCOL_TEACHER = False  # deprecated alias; synced when PHASE1_CHEM_BIOLINK_TEACHER is set via CLI/--set
    BRANCH_USE_TEXT_TEACHER = False  # deprecated alias; synced with PHASE1_CHEM_BIOLINK_TEACHER
    BRANCH_TEXT_TEACHER_MODEL = "michiyasunaga/BioLinkBERT-base"
    BRANCH_TEXT_TEACHER_MAX_LEN = 256
    BRANCH_TEXT_TEACHER_WEIGHT = 1.0
    BRANCH_PROTOCOL_TEXT_PATH = _DATA_DIR / "tox21_metadata_for_pubmedbert_freetext.txt"
    BRANCH_TEXT_TEACHER_TOKENS_PATH = ASSAY_EMBEDDINGS_DIR / "text_teacher_protocol_tokens.pt"
    TEXT_TEACHER_EMBEDDING_CACHE = None
    # Trained teachers from ``distill_stadalone.py`` (optional; used by branch MC runner).
    # Prefer embedding caches (.pkl) when available; otherwise load .pt and build cache once at startup.
    TRAINED_BI_TEACHER_CACHE_PATH: Optional[Path] = None
    TRAINED_TEXT_TEACHER_CACHE_PATH: Optional[Path] = None
    TRAINED_BI_TEACHER_STATE_PATH: Optional[Path] = None
    TRAINED_TEXT_TEACHER_STATE_PATH: Optional[Path] = None

    # Phase 2
    BRANCH_ACTIVITY_THRESHOLD = "argmax"

    BRANCH_MECH_LOSS_WEIGHT = 2.0            # DEFAULT: 1 to 2
    BRANCH_NONMECH_LOSS_WEIGHT = 1.0
    # Phase 2 ChemBERTa freeze: True = frozen/cached for all Phase 2; False = trainable from epoch 0.
    BRANCH_PHASE2_FREEZE_CHEMBERTA = False
    # train_stage2_e2_z_regression.py: True = frozen ChemBERTa + h_chem cache; False = live forward.
    STAGE2_FREEZE_CHEMBERTA = True
    # Heads-only ablation: if True, freeze ChemBERTa + non-ChemBERTa shared trunk and train only branch heads
    # (+ head_ac50 if BRANCH_AC50=="joint").
    BRANCH_PHASE2_FREEZE_SHARED_TRUNK = False

    BRANCH_AC50 = "phase2b"
    AC50_LOSS_WEIGHT = 0.5
    BRANCH_AC50_PHASE2B_FREEZE_SHARED_TRUNK = True

    STRICT_INACTIVE_REPLICATE_QC = True
    OUTCOME_AGGREGATION_MODE = "consensus_active_majority_clear_active"
    # CC2=±5 in branch aggregation/labels when enabled (mech + non-mech active; knob name is historical).
    # Mech Mode×sign still applies: agonist assays keep +5 only; antagonist assays would keep -5 only.
    ALLOW_CC2_MAGNITUDE_5_IN_MECH_AGG = True
    # Allowed Curve_class2 for replicate→curve aggregation (``model.ALLOWED_CURVE_CLASS2_FOR_AGG``).
    # "strict" — ±1.1/1.2, ±2.1/2.2, ±4.0 only; "loose" — adds ±1.3/1.4, ±2.3/2.4 (18 values including ±4.0 inactive).
    USE_CC2 = "strict"  # "strict" | "loose"

    # --- Branch runner (`mc_ensemble_branch_meanpoolStudent_noddp.py`) ---
    # Phase 2: weighted CE on mechanism + non-mechanism branch heads (BRANCH_MECH_LOSS_WEIGHT / BRANCH_NONMECH_LOSS_WEIGHT).
    # Phase 2b (unless disabled): MSE on AC50; outcome heads frozen there.
    # DataLoader: EMFILE risk → set BRANCH_DATALOADER_NUM_WORKERS to 4 (or lower).
    BRANCH_DATALOADER_NUM_WORKERS = None  # None → min(NUM_WORKERS, 8); lower if DataLoader EMFILE / worker crashes
    BRANCH_EVAL_NUM_WORKERS = 0
    # BRANCH_EVAL_EXCLUDED_POOL: True → after each MC iter, evaluate on pairs excluded from the balanced pool (activity_label_cc2==-1);
    # predictions use the mechanism vs non-mechanism head by Mode (branch_is_mech), same as val/test.
    BRANCH_EVAL_EXCLUDED_POOL = False
    # True: each MC iter, evaluate on (SMILES, Protocol) curves built only from disallowed Curve_class2 replicates
    # (outside ALLOWED_CURVE_CLASS2_FOR_AGG); same forward pass as test; observed outcomes in dropped_cc2_curve_observed.csv.
    BRANCH_EVAL_DROPPED_CC2_POOL = False
    # When excluded eval is on: False = skip excluded_outcome_report_iter*.txt (MC summary still has excluded metrics).
    BRANCH_WRITE_EXCLUDED_OUTCOME_REPORT_TXT = False
    # True: sum nn.Embedding for Target_category, Cell_type, Mode, Technology, is_ratio into assay side (same categoricals as model.py backbone).
    BRANCH_SAVE_CHECKPOINTS = False
    # After last MC iter: run embedding probes + UMAP/t-SNE on the in-memory student (no .pt). Or CLI --embedding-after-mc.
    BRANCH_RUN_EMBEDDING_AFTER_MC = False  # False only the first mc_iter; True for all mc_iters
    BRANCH_EMBEDDING_AFTER_MC_SUBDIR = "embedding_quality_after_mc"
    BRANCH_EMBEDDING_VIZ_SPLIT = "val,test"  # "train" "val" "test" for dataset
    BRANCH_EMBEDDING_METHODS = "umap,tsne"
    BRANCH_EMBEDDING_MAX_VIZ = 8000
    # p(active) threshold: None = grid-search on val; float in (0,1) = fixed; "argmax" = branch argmax only (default).

    # ---------------------------------------------------------------------
    # Advanced knobs (usually leave unchanged)
    # ---------------------------------------------------------------------
    MC_ACTIVE_SAMPLE_FRAC = 1.0
    MC_SPLIT_TRAIN_FRAC = 0.7
    MC_SPLIT_VAL_FRAC = 0.15
    # Flat 4-class outcome reweighting in ``tox21_mc_protocol_runtime`` / ``compute_outcome_class_weights`` only.
    # Branch runner uses ``BRANCH_MECH_LOSS_WEIGHT`` / ``BRANCH_NONMECH_LOSS_WEIGHT`` instead (no EMPHASIS_FACTOR).
    # EMPHASIS_FACTOR = 2.0

    # -----------------------
    # Advanced: reporting (AC50 correlation groups)
    # -----------------------
    BRANCH_AC50_CORR_MIN_PAIRS = 5
    # Optional: write branch diagnostics text files per split/iter.
    WRITE_BRANCH_DIAGNOSTICS_TXT = False
    # Optional: on startup, assert ``mc.collapse_outcome`` matches ``model.collapse_outcome`` (imports ``model``).
    BRANCH_ASSERT_COLLAPSE_OUTCOME_MATCH = False
    # After MC: branch_test_predictions_mechanism_mc_ensemble.csv and branch_test_predictions_nonmechanism_mc_ensemble.csv
    # (mean±std of softmax over iterations where each pair was in test); non-mech True_outcome uses CC2 (nonmech2_label).
    # Also branch_mech_to_nonmech_active_protocol_counts.csv (SMILES × mech protocol; non-mech active %%).
    BRANCH_WRITE_TEST_PREDICTION_CSVS = True
    # Val/test ``*_outcome_report_iter*.txt``, ``*_branch_diagnostics_iter*.txt``,
    # ``activity_threshold_iter*.json``, mid-run external MC-ensemble CSVs, and mid-run
    # ``branch_mc_summary.*`` / ``branch_mc_per_iteration.csv`` / final classification report:
    # write every N MC iters (0, N, 2N, …) and always on the last iter.
    # ``1`` = every iteration; ``<= 0`` = never write mid-run (external CSVs + summary still written once after all MCs).
    # Those running files in ``RESULT_DIR`` are overwritten. Numbered copies are separate:
    # ``BRANCH_PREDICTION_SNAPSHOT_EVERY``.
    BRANCH_ITER_TEXT_REPORT_EVERY = 10
    # Keep a new folder ``Iter{k}/`` after every k completed MC iterations (50, 100, 150, …).
    # Each folder gets the internal Tox21 test ensemble CSVs, the external LOPAC ensemble TSVs,
    # and ``branch_mc_summary.*`` for the ensemble so far. Earlier ``Iter*`` folders are left in place.
    # ``<= 0`` disables these numbered copies. The final files in ``RESULT_DIR`` are still written at the end.
    BRANCH_PREDICTION_SNAPSHOT_EVERY = 50


# Names aligned with the "Core knobs" block on ``ProtocolConfig`` (for startup logging).
PROTOCOL_CONFIG_CORE_KNOB_KEYS: Tuple[str, ...] = (
    "N_MC_ITERATIONS",
    "STRICT_INACTIVE_REPLICATE_QC",
    "USE_CC2",
    "OUTCOME_AGGREGATION_MODE",
    "INACTIVE_RATIO",
    "USE_SHUFFLE_DR_PROTOCOL",
    "PHASE1_DISTILL_LOSS",
    "PHASE1_DISTILL_MSE_ALPHA",
    "BRANCH_CURVE_DISTILL",
    "BRANCH_CURVE_POOL_DISTILL_WEIGHT",
    "BRANCH_CURVE_TOK_DISTILL_WEIGHT",
    "PHASE1_CHEM_BIOLINK_TEACHER",
    "BRANCH_TEXT_TEACHER_MODEL",
    "BRANCH_TEXT_TEACHER_MAX_LEN",
    "BRANCH_TEXT_TEACHER_WEIGHT",
    "BRANCH_PROTOCOL_TEXT_PATH",
    "BRANCH_TEXT_TEACHER_TOKENS_PATH",
    "BRANCH_DATALOADER_NUM_WORKERS",
    "BRANCH_EVAL_NUM_WORKERS",
    "BRANCH_EVAL_EXCLUDED_POOL",
    "BRANCH_EVAL_DROPPED_CC2_POOL",
    "BRANCH_USE_ASSAY_METADATA_EMB",
    "BRANCH_TOXPRINT_FEATURES_PATH",
    "EXTERNAL_TOXPRINT_FEATURES_PATH",
    "BRANCH_TOXPRINT_KEY_COLUMN",
    "BRANCH_GENERATE_FINGERPRINTS",
    "BRANCH_TOXPRINT_GENERATE_BACKEND",
    "BRANCH_MORGAN_N_BITS",
    "BRANCH_MORGAN_RADIUS",
    "BRANCH_STRUCTURE_MODE",
    "BRANCH_FEATURE_FUSION",
    "PHASE1_CLS_FUSION",
    "PHASE1_DISTILLATION",
    "BRANCH_MECH_LOSS_WEIGHT",
    "BRANCH_NONMECH_LOSS_WEIGHT",
    "BRANCH_PHASE2_FREEZE_CHEMBERTA",
    "STAGE2_FREEZE_CHEMBERTA",
    "BRANCH_PHASE2_FREEZE_SHARED_TRUNK",
    "BRANCH_AC50",
    "BRANCH_AC50_PHASE2B_FREEZE_SHARED_TRUNK",
    "BRANCH_PHASE2_EARLY_STOP_METRIC",
    "EXTERNAL_DATA_PATH",
    "EXTERNAL_CHEMISTRY_FILTER",
    "EXTERNAL_FILTER_MW",
    "EXTERNAL_FILTER_HEAVY_ATOMS",
    "EXTERNAL_SIMILARITY_FILTER",
    "EXTERNAL_PROTOCOL_ALLOWLIST",
    "EXTERNAL_LABELS_DIR",
    "EXTERNAL_EVAL_THRESHOLDS",
    "BRANCH_TRAIN_LOSS_BRANCHES",
    "BRANCH_PER_PROTOCOL_BALANCE",
    "BRANCH_SINGLE_PROTOCOL",
    "BRANCH_UNION_PROTOCOLS",
    "BRANCH_UNION_POOL_MODE",
    "BRANCH_CUSTOM_POOL_PATH",
    "BRANCH_CUSTOM_TEACHER_OVERLAY_PATH",
    "PHASE1_CO_ADAPT_TEACHER",
    "PHASE1_CLS_SCALAR_MIX",
    "BRANCH_SAVE_CHECKPOINTS",
    "BRANCH_RUN_EMBEDDING_AFTER_MC",
    "BRANCH_WRITE_TEST_PREDICTION_CSVS",
    "BRANCH_PREDICTION_SNAPSHOT_EVERY",
    "BRANCH_ACTIVITY_THRESHOLD",
    "DETERMINISTIC_CUDA",
    "SEED",
)

def log_core_knobs(cfg: Optional[Any] = None) -> None:
    """Log the core tuning attributes from ``ProtocolConfig`` (or another config object with the same names)."""
    c = cfg if cfg is not None else ProtocolConfig
    logging.info("=" * 70)
    logging.info("ProtocolConfig core knobs (config.py)")
    logging.info("=" * 70)
    for key in PROTOCOL_CONFIG_CORE_KNOB_KEYS:
        if hasattr(c, key):
            logging.info("  %s = %r", key, getattr(c, key))
        else:
            logging.info("  %s = <missing on config>", key)
    logging.info("=" * 70)


# --- Branch runner quick reference ---
# BRANCH_AC50="phase2b"|"joint"|"none" · BRANCH_PHASE2_FREEZE_CHEMBERTA · BRANCH_PHASE2_FREEZE_SHARED_TRUNK · BRANCH_AC50_PHASE2B_FREEZE_SHARED_TRUNK
# BRANCH_PHASE2_EARLY_STOP_METRIC: None → OUTCOME_EARLY_STOP_METRIC;
#   "loss" | "auto" | "macro_f1" | "mech_ag_ant_f1" | "nonmech2_f1"
#   auto / pool-aware: non-mechanism protocols → nonmech2_f1; mechanism → mech_ag_ant_f1
#   (support-aware: agonist-only or antagonist-only protocols omit the missing class).
# BRANCH_SINGLE_PROTOCOL / CLI --protocol: train MC pool on one Protocol_name only (any assay);
#   full protocol embedding table kept; training defaults adapt to mech vs non-mech Mode.
# BRANCH_UNION_PROTOCOLS: comma-separated source assays; rebuild chemical-level union pool in memory
#   each MC launch (active = OR across protocols; average active embeddings). Pair with --protocol
#   = fresh pseudo-protocol name. No pool/overlay pickles required.
# BRANCH_CUSTOM_POOL_PATH (+ optional BRANCH_CUSTOM_TEACHER_OVERLAY_PATH): replace MC pool after labeling
#   with a prebuilt chemical-level / pseudo-protocol set (offline build_protocol_union_pool.py).
#   Prefer BRANCH_UNION_PROTOCOLS unless you need a frozen artifact.
# CLI: --phase1-dr-teacher (bi|cls|…) · --phase1-chem-biolink-teacher · --phase2-student-mode; legacy --phase1-teacher / --teacher.
# BRANCH_USE_ASSAY_METADATA_EMB: assay categoricals (model.py) summed with protocol_emb in the student
# BRANCH_STRUCTURE_MODE (chemberta|toxprint|both) + BRANCH_TOXPRINT_FEATURES_PATH when toxprint|both: see mc_ensemble_branch_*
# BRANCH_TOXPRINT_KEY_COLUMN: dataframe + file row id (e.g. compound_id vs SMILES)
# Threshold: BRANCH_ACTIVITY_THRESHOLD default "argmax"; None = val grid-search; float = fixed · EMFILE: lower BRANCH_DATALOADER_NUM_WORKERS
# EXTERNAL_PROTOCOL_ALLOWLIST: None|all = full panel at external inference; "er_agonist_viability" = 3 ER agonists + *viability*;
#   or comma-separated Protocol_name list. Ignored when BRANCH_SINGLE_PROTOCOL / --protocol is set (external = that protocol).
#   Also sets BRANCH_TRAIN_LOSS_BRANCHES (mech / nonmech / both) from Mode(s) of the external list.
# BRANCH_SINGLE_PROTOCOL / CLI --protocol: train MC pool on one Protocol_name only; full protocol embedding table kept.

# Phase 1: distillation on teacher CLS ↔ student (embedding alignment).
# Phase 2: mechanism + non-mechanism branch CE; optional joint AC50. Phase 2b: AC50 head only when BRANCH_AC50=="phase2b".

"""
BRANCH_AC50 = "phase2b"
This controls when AC50 is trained relative to outcome heads:

"phase2b" (what you have):
Phase 2 trains outcome (mech + non-mech heads, and whatever else is in that phase).
Phase 2b is a separate stage that trains AC50 only (typically with the rest of the model frozen or heavily frozen so classification does not fight regression).

"joint": AC50 loss is added inside Phase 2 together with outcome losses (scaled by AC50_LOSS_WEIGHT).

"none": No AC50 training at all.

So "phase2b" = “stabilize outcome first, then fit AC50 in a dedicated follow-up.”
BRANCH_AC50_PHASE2B_FREEZE_SHARED_TRUNK = True
This is the Phase 2b safety switch:

True: In Phase 2b, you mainly (or only) train head_ac50. The shared trunk that produces z_student—things like cls_projector and protocol embedding—stays frozen, so the representation used for outcomes does not drift while you optimize AC50.

Why: Jointly training AC50 and classification often hurts the outcome heads; freezing the trunk in 2b keeps Phase 2’s learned z stable while AC50 catches up.

So in one line: Phase 2 = learn outcomes; Phase 2b = learn AC50 on top of a fixed embedding space.
"""
