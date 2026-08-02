"""Phase 4 gates for the native vision pathway (paper section 2.4)."""

from __future__ import annotations

import pytest
import torch

from kimi3.config import ViTConfig, count_vit_params, load_config
from kimi3.vision.moonvit import MoonViTV2, pixel_shuffle, pixel_unshuffle
from kimi3.vision.packing import (
    VISION_PLACEHOLDER,
    interleave_multimodal,
    scatter_vision_embeddings,
)
from kimi3.vision.projector import VisionProjector
from kimi3.vision.synth import SyntheticVisionSource


def small_cfg(**kw) -> ViTConfig:
    base = dict(n_layers=2, dim=32, num_heads=4, patch_size=14, mlp_hidden=64,
                pixel_shuffle=2, temporal_pool=2)
    base.update(kw)
    return ViTConfig(**base)


# --- architecture -----------------------------------------------------------


def test_no_bias_terms_anywhere() -> None:
    """Section 2.4: MoonViT-V2 removes all bias terms from its linear and
    attention projections -- part of the from-scratch stability recipe."""
    vit = MoonViTV2(small_cfg())
    for name, module in vit.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv2d)):
            assert module.bias is None, f"{name} has a bias term"


def test_uses_rmsnorm_not_layernorm() -> None:
    from kimi3.modules.norm import RMSNorm

    vit = MoonViTV2(small_cfg())
    assert any(isinstance(m, RMSNorm) for m in vit.modules())
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in vit.modules())


def test_forward_shape_for_images() -> None:
    cfg = small_cfg()
    vit = MoonViTV2(cfg)
    out = vit(torch.randn(2, 3, 56, 56))
    # 4x4 patches -> 2x2 after the pixel shuffle -> 4 tokens of 4x width.
    assert out.shape == (2, 4, cfg.dim * cfg.pixel_shuffle**2)
    assert out.shape[-1] == vit.output_dim()


def test_video_shares_all_parameters_with_images() -> None:
    """Images and videos are processed with fully shared parameters, so the
    temporal pass adds no weights."""
    vit = MoonViTV2(small_cfg())
    n_before = sum(p.numel() for p in vit.parameters())
    vit(torch.randn(4, 3, 56, 56), frames=4)
    assert sum(p.numel() for p in vit.parameters()) == n_before


def test_temporal_pooling_compresses_the_time_axis() -> None:
    cfg = small_cfg(temporal_pool=2)
    vit = MoonViTV2(cfg)
    one = vit(torch.randn(1, 3, 56, 56), frames=1)
    four = vit(torch.randn(4, 3, 56, 56), frames=4)
    # 4 frames pooled by 2 give 2 effective frames, hence 2x the single-frame tokens.
    assert four.shape[1] == one.shape[1] * 2


def test_pixel_shuffle_is_lossless() -> None:
    """Tokens are cut 4x by rearranging information, not discarding it."""
    x = torch.randn(2, 8, 8, 16)
    shuffled = pixel_shuffle(x, 2)
    assert shuffled.shape == (2, 4, 4, 64)
    assert torch.equal(pixel_unshuffle(shuffled, 2), x)


def test_pixel_shuffle_cuts_token_count_fourfold() -> None:
    cfg = small_cfg(pixel_shuffle=2)
    vit = MoonViTV2(cfg)
    with_shuffle = vit.n_tokens(56, 56)
    plain = MoonViTV2(small_cfg(pixel_shuffle=1)).n_tokens(56, 56)
    assert plain == 4 * with_shuffle


def test_large_inputs_stay_affordable_in_context() -> None:
    """3584x3584 must fit inside the 1M-token window (section 2.4)."""
    cfg = load_config("configs/k3_2p8t.yaml").model.vit
    hp = wp = 3584 // cfg.patch_size
    tokens = (hp // cfg.pixel_shuffle) * (wp // cfg.pixel_shuffle)
    assert tokens < 1_000_000
    # And the shuffle is what buys the headroom.
    assert tokens * cfg.pixel_shuffle**2 == hp * wp


def test_parameter_count_matches_the_paper() -> None:
    cfg = load_config("configs/k3_2p8t.yaml")
    n_vit, _ = count_vit_params(cfg.model.vit, cfg.model.dim)
    built = MoonViTV2(cfg.model.vit)
    actual = sum(p.numel() for p in built.parameters())
    assert abs(actual - 401e6) / 401e6 < 0.01
    assert abs(actual - n_vit) / n_vit < 0.001


def test_gradients_reach_the_patch_embedding() -> None:
    """Trained from scratch means the tower really is optimised end to end."""
    vit = MoonViTV2(small_cfg())
    vit(torch.randn(2, 3, 56, 56)).square().mean().backward()
    assert vit.patch_embed.weight.grad is not None
    assert float(vit.patch_embed.weight.grad.abs().sum()) > 0


# --- projector --------------------------------------------------------------


def test_projector_maps_into_the_backbone_width() -> None:
    cfg = small_cfg()
    vit = MoonViTV2(cfg)
    proj = VisionProjector(cfg, model_dim=64)
    feats = vit(torch.randn(2, 3, 56, 56))
    assert proj(feats).shape == (2, 4, 64)


# --- interleaving -----------------------------------------------------------


def test_interleaved_stream_has_one_objective() -> None:
    """Visual and textual tokens live in a single next-token-prediction stream."""
    from kimi3.data.tokenizer import ByteTokenizer

    tok = ByteTokenizer(512)
    sample = interleave_multimodal(
        [("text", "look: "), ("image", (torch.randn(3, 56, 56), 4)), ("text", " a circle.")],
        tok,
    )
    assert int((sample.token_ids == VISION_PLACEHOLDER).sum()) == 4
    assert sample.n_visual == 4
    # Loss is masked on visual slots: the objective predicts text, not pixels.
    assert torch.all(sample.labels[sample.vision_slots] == -100)
    assert torch.all(sample.labels[: sample.vision_slots[0]] != -100)


def test_vision_embeddings_land_in_their_slots() -> None:
    embeds = torch.zeros(1, 10, 8)
    vision = torch.randn(3, 8)
    slots = torch.tensor([2, 3, 4])
    out = scatter_vision_embeddings(embeds, vision, slots)
    assert torch.allclose(out.view(10, 8)[slots], vision)
    assert torch.all(out.view(10, 8)[0] == 0)


# --- synthetic corpus -------------------------------------------------------


def test_synthetic_scenes_are_deterministic() -> None:
    a = list(SyntheticVisionSource(n=4, seed=3))
    b = list(SyntheticVisionSource(n=4, seed=3))
    for x, y in zip(a, b):
        assert torch.equal(x.pixels, y.pixels)
        assert x.caption == y.caption


def test_coordinate_supervision_in_both_formats() -> None:
    """Section 3.1: coordinates are supplied in absolute *and* normalised [0,1]
    form, which is what makes localisation resolution-robust."""
    scene = next(iter(SyntheticVisionSource(n=1, seed=0, height=56, width=56)))
    absolute = scene.coordinates(normalized=False)
    normalised = scene.coordinates(normalized=True)
    assert len(absolute) == len(normalised) == len(scene.shapes)
    for (_, box_abs), (_, box_norm) in zip(absolute, normalised):
        assert all(0.0 <= c <= 1.0 for c in box_norm)
        assert box_norm[0] == pytest.approx(box_abs[0] / 56)


def test_rendered_shapes_are_actually_visible() -> None:
    scene = next(iter(SyntheticVisionSource(n=1, seed=1)))
    assert float(scene.pixels.max()) > 0.5
    assert scene.caption.startswith("the image shows")
