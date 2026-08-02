"""Native vision pathway: MoonViT-V2 and the projector (paper section 2.4)."""

from kimi3.vision.moonvit import MoonViTV2, pixel_shuffle, pixel_unshuffle
from kimi3.vision.packing import InterleavedSample, interleave_multimodal
from kimi3.vision.projector import VisionProjector
from kimi3.vision.synth import SyntheticVisionSource, render_scene

__all__ = [
    "InterleavedSample",
    "MoonViTV2",
    "SyntheticVisionSource",
    "VisionProjector",
    "interleave_multimodal",
    "pixel_shuffle",
    "pixel_unshuffle",
    "render_scene",
]
