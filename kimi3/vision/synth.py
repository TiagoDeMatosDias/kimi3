"""Offline synthetic multimodal data.

The paper's vision corpus (section 3.1) spans captions, interleaved image-text
documents, OCR, perception, video, and visual coding, with coordinate supervision
provided in both absolute and normalised ``[0, 1]`` formats for
resolution-robust localisation.  None of that is redistributable, so this module
generates a small programmatic stand-in with the same *structure*: rendered
scenes paired with captions and coordinates, in both formats.

That structure is what makes it useful.  The paper substantially scales up programmatic
multimodal data -- code snippets coupled with their rendered visuals across SVG,
3D assets, webpages, games, and CAD -- precisely because the pairing is exact and
machine-checkable.  The same idea makes the whole vision path testable here with
no downloads.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterator

import torch
from torch import Tensor

__all__ = ["Shape", "Scene", "render_scene", "SyntheticVisionSource"]

COLORS = {
    "red": (1.0, 0.2, 0.2),
    "green": (0.2, 0.8, 0.3),
    "blue": (0.25, 0.4, 0.95),
    "yellow": (0.95, 0.85, 0.2),
}


@dataclass
class Shape:
    kind: str
    color: str
    cx: int
    cy: int
    size: int

    def bbox(self) -> tuple[int, int, int, int]:
        h = self.size // 2
        return self.cx - h, self.cy - h, self.cx + h, self.cy + h


@dataclass
class Scene:
    pixels: Tensor              # (3, H, W) in [0, 1]
    shapes: list[Shape]
    caption: str
    height: int
    width: int

    def coordinates(self, normalized: bool) -> list[tuple[str, tuple[float, ...]]]:
        """Coordinate supervision in absolute or normalised ``[0,1]`` form."""
        out = []
        for s in self.shapes:
            x0, y0, x1, y1 = s.bbox()
            if normalized:
                box = (x0 / self.width, y0 / self.height, x1 / self.width, y1 / self.height)
            else:
                box = (float(x0), float(y0), float(x1), float(y1))
            out.append((f"{s.color} {s.kind}", box))
        return out


def render_scene(
    shapes: list[Shape], height: int, width: int, *, background: float = 0.1
) -> Tensor:
    """Rasterise shapes onto a canvas.  Deterministic and dependency-free."""
    canvas = torch.full((3, height, width), background)
    ys = torch.arange(height).view(-1, 1)
    xs = torch.arange(width).view(1, -1)
    for shape in shapes:
        colour = torch.tensor(COLORS[shape.color]).view(3, 1, 1)
        half = shape.size // 2
        if shape.kind == "square":
            mask = (
                (xs >= shape.cx - half) & (xs <= shape.cx + half)
                & (ys >= shape.cy - half) & (ys <= shape.cy + half)
            )
        elif shape.kind == "circle":
            mask = ((xs - shape.cx) ** 2 + (ys - shape.cy) ** 2) <= half**2
        else:  # triangle
            mask = (
                (ys >= shape.cy - half) & (ys <= shape.cy + half)
                & ((xs - shape.cx).abs() <= (ys - (shape.cy - half)) // 2)
            )
        canvas = torch.where(mask.unsqueeze(0), colour.expand(3, height, width), canvas)
    return canvas


class SyntheticVisionSource:
    """Deterministic scenes with captions and coordinates."""

    KINDS = ("square", "circle", "triangle")

    def __init__(self, n: int = 64, height: int = 56, width: int = 56, seed: int = 0):
        self.n = n
        self.height = height
        self.width = width
        self.seed = seed

    def __iter__(self) -> Iterator[Scene]:
        rng = random.Random(self.seed)
        for _ in range(self.n):
            count = rng.randint(1, 3)
            shapes = []
            for _ in range(count):
                size = rng.randint(8, 18)
                shapes.append(
                    Shape(
                        kind=rng.choice(self.KINDS),
                        color=rng.choice(list(COLORS)),
                        cx=rng.randint(size, self.width - size),
                        cy=rng.randint(size, self.height - size),
                        size=size,
                    )
                )
            parts = [f"a {s.color} {s.kind}" for s in shapes]
            caption = "the image shows " + " and ".join(parts) + "."
            yield Scene(
                pixels=render_scene(shapes, self.height, self.width),
                shapes=shapes,
                caption=caption,
                height=self.height,
                width=self.width,
            )
