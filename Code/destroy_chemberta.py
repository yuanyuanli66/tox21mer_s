"""
Replace ChemBERTa with a random but trainable encoder by re-initializing
all parameters in ``model.chemberta``. The architecture (tokenizer, hidden
size, etc.) is unchanged; only weights are randomized.

Used when ``ProtocolConfig.USE_RANDOM_CHEMBERTA`` is True: runners call
``destroy_chemberta(model)`` and ``reset_and_freeze_protocol_embedding(model)``
after building the student so Phase~1 does not start from pretrained
ChemBERTa weights (ChemBERTa cache is disabled in that mode).
"""
from __future__ import annotations

import torch.nn as nn


def destroy_chemberta(model: nn.Module) -> None:
    """Re-init every submodule of ``model.chemberta`` that exposes ``reset_parameters``."""
    if not hasattr(model, "chemberta"):
        return
    for m in model.chemberta.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()


def reset_and_freeze_protocol_embedding(model: nn.Module) -> None:
    """Re-init ``model.protocol_emb``, then freeze it (``requires_grad=False``)."""
    if not hasattr(model, "protocol_emb"):
        return
    for m in model.protocol_emb.modules():
        if hasattr(m, "reset_parameters"):
            m.reset_parameters()
    for p in model.protocol_emb.parameters():
        p.requires_grad = False
