"""Interleaving visual and textual tokens in one stream (paper section 3.3).

K3 is natively multimodal: text, images, and video are processed by a single
shared backbone within one context, jointly optimised from the *start* of
training rather than grafted on through a post-hoc alignment stage.  There is
one objective -- next-token prediction over a stream in which visual and textual
tokens are interleaved.

The practical consequence the paper highlights: rendered outputs and the code
that produced them live in the same token stream, so the model can write code,
inspect the screenshot, and iterate on the visual artifact with no cross-model
hand-off.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

__all__ = ["InterleavedSample", "interleave_multimodal", "VISION_PLACEHOLDER"]

#: Reserved id marking a slot whose embedding comes from the vision tower.
VISION_PLACEHOLDER = -1


@dataclass
class InterleavedSample:
    token_ids: Tensor           # (seq,) with VISION_PLACEHOLDER at visual slots
    labels: Tensor              # (seq,) -100 where loss is masked
    vision_slots: Tensor        # (n_visual,) positions of the visual tokens
    doc_ids: Tensor             # (seq,)
    images: list[Tensor] = field(default_factory=list)

    @property
    def n_visual(self) -> int:
        return int(self.vision_slots.numel())


def interleave_multimodal(
    segments: list[tuple[str, object]],
    tokenizer,
    *,
    doc_id: int = 0,
    mask_visual_loss: bool = True,
) -> InterleavedSample:
    """Build one interleaved sample.

    ``segments`` is an ordered list of ``("text", str)`` and
    ``("image", (pixels, n_tokens))`` entries.  Visual positions carry a
    placeholder id; the model substitutes projector outputs at those slots.

    Loss is masked on visual positions: the objective predicts *text* given
    interleaved context, not pixels.
    """
    ids: list[int] = []
    labels: list[int] = []
    slots: list[int] = []
    images: list[Tensor] = []

    for kind, payload in segments:
        if kind == "text":
            encoded = tokenizer.encode(str(payload))
            ids.extend(encoded)
            labels.extend(encoded)
        elif kind == "image":
            pixels, n_tokens = payload  # type: ignore[misc]
            images.append(pixels)
            start = len(ids)
            ids.extend([VISION_PLACEHOLDER] * n_tokens)
            labels.extend([-100 if mask_visual_loss else VISION_PLACEHOLDER] * n_tokens)
            slots.extend(range(start, start + n_tokens))
        else:
            raise ValueError(f"unknown segment kind {kind!r}")

    n = len(ids)
    return InterleavedSample(
        token_ids=torch.tensor(ids, dtype=torch.long),
        labels=torch.tensor(labels, dtype=torch.long),
        vision_slots=torch.tensor(slots, dtype=torch.long),
        doc_ids=torch.full((n,), doc_id, dtype=torch.long),
        images=images,
    )


def scatter_vision_embeddings(
    token_embeds: Tensor, vision_embeds: Tensor, slots: Tensor
) -> Tensor:
    """Substitute projector outputs into the placeholder positions.

    ``token_embeds`` is ``(B, T, D)``, ``vision_embeds`` is ``(n_visual, D)``,
    and ``slots`` indexes the flattened batch-sequence.
    """
    b, t, d = token_embeds.shape
    flat = token_embeds.reshape(b * t, d).clone()
    flat[slots] = vision_embeds.to(flat.dtype)
    return flat.view(b, t, d)
