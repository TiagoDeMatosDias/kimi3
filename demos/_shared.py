"""Loading helpers shared by the demos.

Kept separate so each demo file reads as the one idea it is demonstrating rather
than as forty lines of setup followed by six lines of point.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Windows consoles default to the legacy cp1252 code page, which cannot encode
# the box-drawing separators the demos print.  Reconfigure stdout to UTF-8 so
# they render instead of raising UnicodeEncodeError.  Every demo imports this
# module, so the fix applies to all of them.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):
    pass

from kimi3.config import load_config  # noqa: E402
from kimi3.data.tokenizer import ByteTokenizer, build_tokenizer  # noqa: E402
from kimi3.model import Kimi3ForCausalLM  # noqa: E402

#: Every checkpoint here was trained at sequence length 256.  The curriculum is
#: pinned to that so the config matches the weights being loaded.
SEQ_LEN = 256

#: Each name maps to the published inference checkpoint first, then to the full
#: training checkpoint it was exported from.  The published files are weights only
#: in fp16 (43 MB); the training files carry Muon and AdamW state as well (224 MB,
#: above GitHub's 100 MB per-file limit) and are what you need to resume training.
CHECKPOINTS = {
    "800": [ROOT / "checkpoints/nano-800.pt", ROOT / "runs/extended/ckpt-800.pt"],
    "1400": [ROOT / "checkpoints/nano-1400.pt", ROOT / "runs/extended/ckpt-1400.pt"],
    "3000": [ROOT / "checkpoints/nano-3000.pt", ROOT / "runs/extended/ckpt-3000.pt"],
    "real-300": [ROOT / "checkpoints/p5-real-300.pt", ROOT / "runs/p5/real-corpus.pt"],
    "filler-300": [ROOT / "checkpoints/p5-filler-300.pt",
                   ROOT / "runs/p5/synthetic-filler.pt"],
}


def nano_config():
    cfg = load_config(ROOT / "configs/k3_nano.yaml")
    return replace(cfg, train=replace(
        cfg.train,
        data=replace(cfg.train.data, seq_len=SEQ_LEN),
        curriculum=tuple(SEQ_LEN + i for i in range(4)),
    ))


def resolve(name: str) -> Path | None:
    """First existing file for ``name``, or an explicit path, else ``None``."""
    for candidate in CHECKPOINTS.get(name, [Path(name)]):
        if Path(candidate).exists():
            return Path(candidate)
    return None


def load(name: str = "3000", *, device: str = "cpu", config: str | None = None):
    """Return ``(model, tokenizer)`` for a named checkpoint.

    Without ``config`` this is the nano demo path: every published checkpoint
    here was trained at the nano shape, so the model is built from the nano
    config and a 512-symbol tokenizer.  Pass ``config`` to load a checkpoint
    trained at a different shape (e.g. ``configs/k3_nano.yaml``); the model and
    tokenizer are then built to match that config instead.
    """
    path = resolve(name)
    if path is None:
        available = ", ".join(k for k in CHECKPOINTS if resolve(k))
        raise SystemExit(
            f"no checkpoint found for {name!r}\n"
            f"  looked in: {', '.join(str(p) for p in CHECKPOINTS.get(name, []))}\n"
            f"  available: {available or '(none — see demos/README.md to train them)'}"
        )
    if config is not None:
        p = Path(config)
        cfg = load_config(p if p.exists() else ROOT / config)
        model = Kimi3ForCausalLM(cfg).to(device)
    else:
        model = Kimi3ForCausalLM(nano_config()).to(device)
    blob = torch.load(path, map_location=device, weights_only=False)
    # Published checkpoints are a bare state_dict; training checkpoints wrap the
    # weights alongside optimizer state.  load_state_dict casts on copy_, so an
    # fp16 or bf16 checkpoint loads straight into the matching model dtype.
    state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    model.load_state_dict(state)
    model.eval()
    tok = build_tokenizer(cfg.train.data, cfg.model.vocab_size) if config is not None else ByteTokenizer(512)
    return model, tok


@torch.no_grad()
def complete(model, tok, prompt: str, *, n: int = 90, temperature: float = 0.7,
             top_p: float = 0.9, seed: int = 7, device: str = "cpu") -> str:
    """Continue ``prompt``.  Seeded, so a demo shows the same thing twice."""
    torch.manual_seed(seed)
    ids = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(ids, max_new_tokens=n, temperature=temperature, top_p=top_p)
    return tok.decode(out[0].tolist())


def head(text: str, lines: int = 3, width: int = 92) -> str:
    kept = [ln[:width] for ln in text.split("\n")[:lines]]
    while kept and not kept[-1].strip():
        kept.pop()
    return "\n".join(kept)


def rule(title: str = "", width: int = 78) -> None:
    print(f"\n{'─' * width}" if not title else f"\n── {title} " + "─" * max(0, width - len(title) - 4))
