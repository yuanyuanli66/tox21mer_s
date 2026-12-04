"""
Shuffle ``dr_tokens`` and protocol indices within each batch to break the true
chemical × protocol correspondence. Used when ``ProtocolConfig.USE_SHUFFLE_DR_PROTOCOL``
is True during Phase~1 distillation only (see ``tox21_mc_protocol_runtime``).
"""
from __future__ import annotations

import torch


def shuffle_dr_and_protocol_in_batch(batch: dict) -> None:
    """In-place: permute ``protocol_indices``, ``dr_tokens``, ``dr_valid_mask`` with one ``randperm``."""
    batch_size = batch["protocol_indices"].size(0)
    device = batch["protocol_indices"].device
    perm = torch.randperm(batch_size, device=device)
    batch["protocol_indices"] = batch["protocol_indices"][perm]
    if "dr_tokens" in batch:
        batch["dr_tokens"] = batch["dr_tokens"][perm]
    if "dr_valid_mask" in batch and batch["dr_valid_mask"] is not None:
        batch["dr_valid_mask"] = batch["dr_valid_mask"][perm]
