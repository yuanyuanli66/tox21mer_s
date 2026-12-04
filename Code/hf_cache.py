"""Hugging Face / Transformers: load pretrained weights from local disk only.

Policy (project rule): download once into the HF hub cache; never check, refresh,
or download at runtime. Training/eval jobs must fail fast if the cache is missing.
"""

from __future__ import annotations

import copy
import logging
import os
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

T = TypeVar("T")

_OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
}

# Resolved snapshot path and one ChemBERTa (tokenizer, model) per local directory.
_RESOLVED_MODEL_PATHS: dict[str, str] = {}
_CHEMBERTA_ONCE: dict[str, tuple] = {}


def prefer_local_hf_cache() -> None:
    """Force hub clients offline for the rest of this process (no Hub checks/updates)."""
    for key, value in _OFFLINE_ENV.items():
        os.environ[key] = value


def _hf_hub_cache_root() -> Path:
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    hub = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hub:
        return Path(hub).expanduser()
    return Path.home() / ".cache" / "huggingface" / "hub"


def _path_is_dir(path: Path) -> bool:
    """``Path.is_dir()`` but treat permission / I/O errors as missing (e.g. DDN from /scratch)."""
    try:
        return path.is_dir()
    except OSError:
        return False


def _path_is_file(path: Path) -> bool:
    try:
        return path.is_file()
    except OSError:
        return False


def _repo_cache_dirname(model_id: str) -> str:
    # Hub on-disk layout: models--org--name (slashes → --)
    return "models--" + model_id.strip().replace("/", "--")


def _snapshot_looks_complete(snap: Path) -> bool:
    """True if snapshot can serve tokenizer and/or weights without Hub."""
    if not _path_is_dir(snap):
        return False
    has_config = _path_is_file(snap / "config.json")
    if not has_config:
        return False
    has_tok = (
        _path_is_file(snap / "tokenizer.json")
        or _path_is_file(snap / "tokenizer_config.json")
        or _path_is_file(snap / "vocab.json")
        or _path_is_file(snap / "spm.model")
    )
    try:
        has_weights = (
            _path_is_file(snap / "model.safetensors")
            or _path_is_file(snap / "pytorch_model.bin")
            or any(snap.glob("model*.safetensors"))
            or any(snap.glob("pytorch_model*.bin"))
        )
    except OSError:
        has_weights = False
    # Need weights for AutoModel; tokenizer files for AutoTokenizer. Require both when present
    # in the repo layout we use (ChemBERTa / BioLinkBERT full snapshots).
    return bool(has_tok and has_weights)


def resolve_local_model_path(model_name: str) -> str:
    """Map a hub id or path to a local directory; pass through existing dirs unchanged.

    Searches ``HUGGINGFACE_HUB_CACHE`` / ``HF_HOME/hub`` / ``~/.cache/huggingface/hub``.
    Tries exact id casing, then a case-insensitive folder match.
    """
    prefer_local_hf_cache()
    raw = str(model_name).strip()
    if not raw:
        raise ValueError("model_name is empty")
    cached = _RESOLVED_MODEL_PATHS.get(raw)
    if cached:
        return cached
    p = Path(raw).expanduser()
    if _path_is_dir(p) and _snapshot_looks_complete(p):
        resolved = str(p.resolve())
        _RESOLVED_MODEL_PATHS[raw] = resolved
        return resolved

    root = _hf_hub_cache_root()
    root_ok = _path_is_dir(root)
    candidates = [
        root / _repo_cache_dirname(raw),
    ]
    # Case-insensitive fallback (DeepChem vs deepchem).
    want = _repo_cache_dirname(raw).lower()
    if root_ok:
        try:
            for child in root.iterdir():
                if _path_is_dir(child) and child.name.lower() == want and child not in candidates:
                    candidates.append(child)
        except OSError:
            pass

    best: Optional[Path] = None
    for repo_dir in candidates:
        snaps = repo_dir / "snapshots"
        if not _path_is_dir(snaps):
            continue
        try:
            ordered = sorted(
                (d for d in snaps.iterdir() if _path_is_dir(d)),
                key=lambda d: d.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            continue
        for snap in ordered:
            if _snapshot_looks_complete(snap):
                best = snap
                break
        if best is not None:
            break

    if best is not None:
        resolved = str(best.resolve())
        _RESOLVED_MODEL_PATHS[raw] = resolved
        return resolved

    if best is None:
        hint_env = (
            "On nodes that cannot read ~/.cache (e.g. /scratch jobs), copy the hub snapshot "
            "onto local disk and set:\n"
            "  export HUGGINGFACE_HUB_CACHE=/scratch/$USER/hf_cache/hub\n"
            "  # or: export HF_HOME=/scratch/$USER/hf_cache\n"
        )
        access = "accessible" if root_ok else "NOT accessible (permission/IO error)"
        raise RuntimeError(
            f"No local Hugging Face snapshot for {raw!r}.\n"
            f"Looked under {root} ({access}).\n"
            f"{hint_env}"
            f"Populate once (networked machine), e.g.\n"
            f"  huggingface-cli download {raw}\n"
            f"Runtime Hub checks/downloads are disabled)."
        )


def load_chemberta_pair(model_name: str):
    """Return a fresh (tokenizer, ChemBERTa) cloned from one local load.

    The snapshot is read from disk once per process. Later calls deepcopy that
    CPU copy so each Monte Carlo student starts from the same pretrained weights
    without touching the hub cache again.
    """
    prefer_local_hf_cache()
    local = resolve_local_model_path(model_name)
    bundle = _CHEMBERTA_ONCE.get(local)
    if bundle is None:
        from transformers import AutoModel, AutoTokenizer

        logging.info("Loading ChemBERTa once from local snapshot %s (later MC students are in-memory copies).", local)
        tok = AutoTokenizer.from_pretrained(local, local_files_only=True)
        model = AutoModel.from_pretrained(local, local_files_only=True)
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        _CHEMBERTA_ONCE[local] = (tok, model)
        bundle = _CHEMBERTA_ONCE[local]
    tok0, model0 = bundle
    return copy.deepcopy(tok0), copy.deepcopy(model0)


def from_pretrained_local(loader: Callable[..., T], model_name: str, **kwargs: Any) -> T:
    """Load a Transformers artifact from a local snapshot directory only."""
    prefer_local_hf_cache()
    local_path = resolve_local_model_path(model_name)
    opts = dict(kwargs)
    opts["local_files_only"] = True
    try:
        return loader(local_path, **opts)
    except Exception as err:
        raise RuntimeError(
            f"Failed to load {model_name!r} from local snapshot {local_path!r} "
            f"(Hub offline; no runtime download/update).\n"
            f"Original error: {err}"
        ) from err
