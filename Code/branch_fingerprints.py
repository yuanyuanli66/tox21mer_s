"""On-demand structure fingerprints for the branch mean-pool student.

ToxPrint (729-d) — same rules for train and external chemicals:
  - Lookup from the primary table (``BRANCH_TOXPRINT_FEATURES_PATH``) and any merged
    external cache (``EXTERNAL_TOXPRINT_FEATURES_PATH``).
  - On miss: official ToxPrint v2 via ``toxprint.compute_toxprint`` (pyCSRML), same as the
    precompute script. Falls back to RDKit MACCS+Morgan surrogate only when pyCSRML is missing
    and ``BRANCH_TOXPRINT_GENERATE_BACKEND=auto``.

Morgan:
  - RDKit circular fingerprint (``GetMorganFingerprintAsBitVect``), ``BRANCH_MORGAN_N_BITS`` wide.

Results are cached per canonical SMILES string in-process.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, MACCSkeys

logger = logging.getLogger(__name__)

_SURROGATE_WARNED = False
_PYCSRML_UNAVAILABLE_WARNED = False
_pyCSRML_fingerprinter = None


def _canonical_smiles(smiles: str) -> str:
    s = str(smiles).strip()
    if not s:
        return ""
    mol = Chem.MolFromSmiles(s)
    if mol is None:
        return s
    try:
        return Chem.MolToSmiles(mol)
    except Exception:
        return s


def morgan_fingerprint_array(
    smiles: str,
    *,
    n_bits: int = 2048,
    radius: int = 2,
) -> np.ndarray:
    """Bit Morgan fingerprint as float32 vector of length ``n_bits``."""
    out = np.zeros(int(n_bits), dtype=np.float32)
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return out
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, int(radius), nBits=int(n_bits))
    DataStructs.ConvertToNumpyArray(fp, out)
    return out


def pyCSRML_available() -> bool:
    """True when ``toxprint.py`` / pyCSRML can compute official ToxPrint fingerprints."""
    global _pyCSRML_UNAVAILABLE_WARNED
    if _get_pyCSRML_fingerprinter() is not None:
        return True
    return False


def _get_pyCSRML_fingerprinter():
    """Lazy singleton ``pyCSRML.Fingerprinter`` (same engine as ``toxprint.compute_toxprint``)."""
    global _pyCSRML_fingerprinter, _PYCSRML_UNAVAILABLE_WARNED
    if _pyCSRML_fingerprinter is not None:
        return _pyCSRML_fingerprinter
    try:
        from pyCSRML import Fingerprinter, TOXPRINT_PATH

        _pyCSRML_fingerprinter = Fingerprinter(TOXPRINT_PATH)
        return _pyCSRML_fingerprinter
    except ImportError as exc:
        if not _PYCSRML_UNAVAILABLE_WARNED:
            logger.warning(
                "pyCSRML not available for on-the-fly ToxPrint (%s). "
                "Install pyCSRML or precompute with toxprint.py.",
                exc,
            )
            _PYCSRML_UNAVAILABLE_WARNED = True
        return None


def toxprint_pyCSRML_vector(smiles: str, dim: int = 729) -> Optional[np.ndarray]:
    """Official 729-bit ToxPrint v2 for one SMILES; None if pyCSRML unavailable."""
    fp = _get_pyCSRML_fingerprinter()
    if fp is None:
        return None
    from toxprint import _mol_from_smiles_safe

    out = np.zeros(int(dim), dtype=np.float32)
    mol = _mol_from_smiles_safe(str(smiles).strip())
    if mol is None:
        return out
    arr, _names = fp.fingerprint(mol)
    return _pad_truncate(np.asarray(arr, dtype=np.float32), int(dim))


def toxprint_pyCSRML_batch(smiles_list: Sequence[str], dim: int = 729) -> Optional[np.ndarray]:
    """Official ToxPrint for a batch; None if pyCSRML unavailable."""
    if not smiles_list:
        return np.zeros((0, int(dim)), dtype=np.float32)
    try:
        from toxprint import compute_toxprint
    except ImportError:
        return None
    matrix, _names = compute_toxprint(list(smiles_list), quiet=True)
    d = int(dim)
    if matrix.shape[1] == d:
        return np.asarray(matrix, dtype=np.float32)
    out = np.zeros((matrix.shape[0], d), dtype=np.float32)
    w = min(matrix.shape[1], d)
    out[:, :w] = matrix[:, :w]
    return out


def toxprint_surrogate_rdkit(smiles: str, dim: int = 729) -> np.ndarray:
    """MACCS (167) + Morgan bits truncated to ``dim`` — RDKit surrogate, not official ToxPrint."""
    global _SURROGATE_WARNED
    if not _SURROGATE_WARNED:
        logger.warning(
            "Generating ToxPrint via RDKit MACCS+Morgan surrogate (dim=%s). "
            "For legacy ToxPrint parity use BRANCH_TOXPRINT_FEATURES_PATH or precomputed .npz.",
            dim,
        )
        _SURROGATE_WARNED = True
    d = int(dim)
    out = np.zeros(d, dtype=np.float32)
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return out
    maccs = np.zeros(167, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), maccs)
    morgan_need = max(0, d - 167)
    if morgan_need > 0:
        morgan = morgan_fingerprint_array(smiles, n_bits=max(morgan_need, 512), radius=2)
        raw = np.concatenate([maccs, morgan])[:d]
    else:
        raw = maccs[:d]
    out[: raw.size] = raw
    return out


def _pad_truncate(vec: np.ndarray, dim: int) -> np.ndarray:
    d = int(dim)
    a = np.asarray(vec, dtype=np.float32).ravel()
    if a.size >= d:
        return a[:d].copy()
    out = np.zeros(d, dtype=np.float32)
    out[: a.size] = a
    return out


class BranchFingerprintResolver:
    """Resolve ToxPrint / Morgan vectors per SMILES with optional file lookup + on-the-fly generation."""

    def __init__(
        self,
        *,
        toxprint_lookup: Optional[Dict[str, np.ndarray]] = None,
        toxprint_dim: int = 729,
        morgan_n_bits: int = 2048,
        morgan_radius: int = 2,
        generate_toxprint: bool = True,
        generate_morgan: bool = True,
        toxprint_backend: str = "auto",
    ) -> None:
        self.toxprint_lookup = toxprint_lookup or {}
        self.toxprint_dim = int(toxprint_dim)
        self.morgan_n_bits = int(morgan_n_bits)
        self.morgan_radius = int(morgan_radius)
        self.generate_toxprint = bool(generate_toxprint)
        self.generate_morgan = bool(generate_morgan)
        self.toxprint_backend = str(toxprint_backend).strip().lower() or "auto"
        self._cache_toxprint: Dict[str, np.ndarray] = {}
        self._cache_morgan: Dict[str, np.ndarray] = {}

    @property
    def has_toxprint_lookup(self) -> bool:
        return len(self.toxprint_lookup) > 0

    def _lookup_toxprint(self, smiles: str, key: str) -> Optional[np.ndarray]:
        if self.toxprint_backend == "rdkit_surrogate":
            return None
        lookup_key = str(smiles).strip()
        for k in (lookup_key, key):
            if k in self.toxprint_lookup:
                return _pad_truncate(self.toxprint_lookup[k], self.toxprint_dim)
        return None

    def _generate_toxprint_vector(self, smiles: str) -> np.ndarray:
        backend = self.toxprint_backend
        if backend in ("auto", "pycsrml", "pyCSRML", "toxprint"):
            vec = toxprint_pyCSRML_vector(smiles, self.toxprint_dim)
            if vec is not None:
                return vec
            if backend in ("pycsrml", "pyCSRML", "toxprint"):
                return np.zeros(self.toxprint_dim, dtype=np.float32)
        if backend in ("auto", "rdkit_surrogate"):
            return toxprint_surrogate_rdkit(smiles, self.toxprint_dim)
        return np.zeros(self.toxprint_dim, dtype=np.float32)

    def _generate_toxprint_batch(self, smiles_list: Sequence[str]) -> np.ndarray:
        backend = self.toxprint_backend
        n = len(smiles_list)
        if backend in ("auto", "pycsrml", "pyCSRML", "toxprint"):
            matrix = toxprint_pyCSRML_batch(smiles_list, self.toxprint_dim)
            if matrix is not None:
                return matrix
            if backend in ("pycsrml", "pyCSRML", "toxprint"):
                return np.zeros((n, self.toxprint_dim), dtype=np.float32)
        if backend in ("auto", "rdkit_surrogate"):
            return np.stack(
                [toxprint_surrogate_rdkit(s, self.toxprint_dim) for s in smiles_list],
                axis=0,
            ).astype(np.float32, copy=False)
        return np.zeros((n, self.toxprint_dim), dtype=np.float32)

    def toxprint_vector(self, smiles: str) -> np.ndarray:
        key = _canonical_smiles(smiles)
        if not key:
            return np.zeros(self.toxprint_dim, dtype=np.float32)
        if key in self._cache_toxprint:
            return self._cache_toxprint[key]
        vec = self._lookup_toxprint(smiles, key)
        if vec is None and self.generate_toxprint and self.toxprint_backend != "file_only":
            vec = self._generate_toxprint_vector(key)
        if vec is None:
            vec = np.zeros(self.toxprint_dim, dtype=np.float32)
        self._cache_toxprint[key] = vec
        return vec

    def morgan_vector(self, smiles: str) -> np.ndarray:
        if not self.generate_morgan:
            return np.zeros(self.morgan_n_bits, dtype=np.float32)
        key = _canonical_smiles(smiles)
        if not key:
            return np.zeros(self.morgan_n_bits, dtype=np.float32)
        if key in self._cache_morgan:
            return self._cache_morgan[key]
        vec = morgan_fingerprint_array(key, n_bits=self.morgan_n_bits, radius=self.morgan_radius)
        self._cache_morgan[key] = vec
        return vec

    def batch_toxprint(self, smiles_list: Sequence[str]) -> np.ndarray:
        """Resolve ToxPrint for a batch.

        Fast path: stripped-SMILES file/cache lookup with **no** RDKit canonicalization.
        Canonicalize + generate only on true misses. This matters for external scoring
        where each chemical is repeated once per protocol — ToxPrint must not be
        recomputed (or even re-canonicalized) per protocol or per MC iteration.
        """
        n = len(smiles_list)
        out = np.zeros((n, self.toxprint_dim), dtype=np.float32)
        gen_smiles: List[str] = []
        gen_idx: List[int] = []
        for i, smi in enumerate(smiles_list):
            raw = str(smi).strip()
            if not raw:
                continue
            # 1) In-process cache by raw key (populated after first resolve).
            if raw in self._cache_toxprint:
                out[i] = self._cache_toxprint[raw]
                continue
            # 2) File lookup by exact stripped id (npz keys) — no RDKit.
            if self.toxprint_backend != "rdkit_surrogate" and raw in self.toxprint_lookup:
                vec = _pad_truncate(self.toxprint_lookup[raw], self.toxprint_dim)
                self._cache_toxprint[raw] = vec
                out[i] = vec
                continue
            # 3) Miss: canonicalize once, retry lookup / generate.
            key = _canonical_smiles(raw)
            if not key:
                self._cache_toxprint[raw] = out[i]
                continue
            if key in self._cache_toxprint:
                vec = self._cache_toxprint[key]
                self._cache_toxprint[raw] = vec
                out[i] = vec
                continue
            vec = self._lookup_toxprint(raw, key)
            if vec is not None:
                self._cache_toxprint[key] = vec
                self._cache_toxprint[raw] = vec
                out[i] = vec
                continue
            if self.generate_toxprint and self.toxprint_backend != "file_only":
                gen_smiles.append(key)
                gen_idx.append(i)
            else:
                self._cache_toxprint[key] = out[i]
                self._cache_toxprint[raw] = out[i]
        if gen_smiles:
            # Deduplicate generate list while mapping back to batch rows.
            uniq: List[str] = []
            uniq_index: Dict[str, int] = {}
            for s in gen_smiles:
                if s not in uniq_index:
                    uniq_index[s] = len(uniq)
                    uniq.append(s)
            generated = self._generate_toxprint_batch(uniq)
            for j, i in enumerate(gen_idx):
                row = generated[uniq_index[gen_smiles[j]]]
                out[i] = row
                self._cache_toxprint[gen_smiles[j]] = row
                raw_i = str(smiles_list[i]).strip()
                if raw_i:
                    self._cache_toxprint[raw_i] = row
        return out

    def batch_morgan(self, smiles_list: Sequence[str]) -> np.ndarray:
        rows = [self.morgan_vector(s) for s in smiles_list]
        return np.stack(rows, axis=0).astype(np.float32, copy=False)

    def batch_tensors(
        self,
        smiles_list: Sequence[str],
        *,
        need_toxprint: bool,
        need_morgan: bool,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        tox_t = None
        morg_t = None
        if need_toxprint:
            tox_t = torch.from_numpy(self.batch_toxprint(smiles_list)).to(device=device, dtype=dtype)
        if need_morgan:
            morg_t = torch.from_numpy(self.batch_morgan(smiles_list)).to(device=device, dtype=dtype)
        return tox_t, morg_t


def build_branch_fingerprint_resolver(
    cfg,
    toxprint_lookup: Optional[Dict[str, np.ndarray]],
    *,
    need_toxprint: bool,
    need_morgan: bool,
    toxprint_generate_on_miss: bool = False,
) -> Optional[BranchFingerprintResolver]:
    """Build resolver when structure mode or flags require generated / hybrid fingerprints."""
    if not need_toxprint and not need_morgan:
        return None
    if not toxprint_generate_on_miss:
        toxprint_generate_on_miss = bool(getattr(cfg, "BRANCH_GENERATE_FINGERPRINTS", False))
    if not toxprint_generate_on_miss and toxprint_lookup is None and need_toxprint:
        return None
    return BranchFingerprintResolver(
        toxprint_lookup=toxprint_lookup,
        toxprint_dim=int(getattr(cfg, "BRANCH_TOXPRINT_IN_DIM", 729)),
        morgan_n_bits=int(getattr(cfg, "BRANCH_MORGAN_N_BITS", 2048)),
        morgan_radius=int(getattr(cfg, "BRANCH_MORGAN_RADIUS", 2)),
        generate_toxprint=bool(need_toxprint and (toxprint_generate_on_miss or not toxprint_lookup)),
        generate_morgan=bool(need_morgan),
        toxprint_backend=str(getattr(cfg, "BRANCH_TOXPRINT_GENERATE_BACKEND", "auto")),
    )
