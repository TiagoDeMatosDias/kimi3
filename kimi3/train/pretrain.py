#!/usr/bin/env python3
"""Pre-training entry point.

    python -m kimi3.train.pretrain --config configs/k3_nano.yaml --steps 300

Data resolution order: pre-packed shards if ``--shards`` is given, else any
sources named on the command line (``--text-dir``, ``--jsonl``), else the
``sources`` listed in the config, else the deterministic synthetic corpus, so the
pipeline runs end to end offline with no arguments at all.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from kimi3.config import Kimi3Config, count_params, load_config
from kimi3.data.packing import PackedDataset
from kimi3.data.preprocess import parallel_text_token_lists, resolve_preprocess_workers
from kimi3.data.sources import (
    JsonlSource,
    Source,
    SyntheticSource,
    TextDirectorySource,
    iter_documents,
)
from kimi3.data.tokenizer import build_tokenizer
from kimi3.model import Kimi3ForCausalLM
from kimi3.train.loop import Trainer, resolve_device

__all__ = ["build_dataset", "main"]


def build_dataset(
    cfg: Kimi3Config,
    *,
    n_docs: int = 512,
    text_dirs: tuple[str, ...] = (),
    jsonl_paths: tuple[str, ...] = (),
    shards: str | None = None,
    text_key: str = "text",
    workers: int = 1,
    dedupe_mode: str = "fuzzy",
    cache_dir: str | Path | None = None,
) -> PackedDataset:
    """Resolve a training set, most explicit source first.

    Pre-packed shards skip tokenisation and packing entirely; they arrive with
    their own ``docids``, so document isolation is carried across the handoff
    rather than reconstructed here.

    When the resolved sources are text directories only, the optimized path
    moves file reading, filtering, and tokenisation into worker processes and
    can reuse a per-file cache.  ``workers=1`` retains the serial path unless a
    cache or non-default dedupe mode requests the optimized local path.
    """
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if shards is not None:
        dataset = PackedDataset.from_shards(shards, seed=cfg.train.data.seed)
        if dataset.seq_len != cfg.train.data.seq_len:
            dataset = dataset.resize(cfg.train.data.seq_len)
        return dataset

    resolved_text_dirs = tuple(text_dirs) if text_dirs else tuple(cfg.train.data.sources)
    use_text_preprocess = (
        bool(resolved_text_dirs)
        and not jsonl_paths
        and (workers > 1 or cache_dir is not None or dedupe_mode != "fuzzy")
    )
    tokenizer = build_tokenizer(cfg.train.data, cfg.model.vocab_size)

    if use_text_preprocess:
        token_lists = parallel_text_token_lists(
            resolved_text_dirs,
            data_cfg=cfg.train.data,
            vocab_size=cfg.model.vocab_size,
            workers=workers,
            cache_dir=cache_dir,
            dedupe_mode=dedupe_mode,
        )
    else:
        sources: list[Source] = [TextDirectorySource(p) for p in text_dirs]
        sources += [JsonlSource(p, text_key=text_key) for p in jsonl_paths]
        if not sources:
            sources = [TextDirectorySource(p) for p in cfg.train.data.sources]
        if not sources:
            sources = [SyntheticSource(n_docs=n_docs, seed=cfg.train.data.seed)]

        token_lists = (
            tokenizer.encode(doc.text, add_bos=True, add_eos=True)
            for doc in iter_documents(sources)
        )
    return PackedDataset(
        token_lists,
        cfg.train.data.seq_len,
        pad_id=tokenizer.pad_id,
        seed=cfg.train.data.seed,
    )


def _apply_overrides(cfg: Kimi3Config, args) -> Kimi3Config:
    """Apply CLI overrides by rebuilding the frozen config."""
    from dataclasses import replace

    data = cfg.train.data
    if args.seq_len:
        data = replace(data, seq_len=args.seq_len)
    if args.batch:
        data = replace(data, micro_batch_size=args.batch)

    train = replace(cfg.train, data=data)
    if args.no_checkpointing:
        train = replace(train, gradient_checkpointing=False)
    if args.no_curriculum:
        # Pin every stage to the working sequence length.
        n = len(train.curriculum)
        train = replace(train, curriculum=tuple(data.seq_len + i for i in range(n)))
    out = replace(cfg, train=train)
    out.validate()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/k3_nano.yaml")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--docs", type=int, default=512)
    ap.add_argument(
        "--text-dir",
        action="append",
        default=[],
        metavar="DIR",
        help="directory of .txt/.md documents; repeatable",
    )
    ap.add_argument(
        "--jsonl",
        action="append",
        default=[],
        metavar="PATH",
        help="JSONL file with one document per line; repeatable",
    )
    ap.add_argument("--text-key", default="text", help="JSONL field holding the text")
    ap.add_argument(
        "--shards",
        default=None,
        metavar="DIR",
        help="pre-packed shard directory (skips tokenisation and packing)",
    )
    ap.add_argument("--out", default=None, help="checkpoint path")
    ap.add_argument("--log", default=None, help="metrics JSONL path")
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="parallel raw-text preprocessing workers (default: up to 4; use 1 to disable)",
    )
    ap.add_argument(
        "--dedupe",
        choices=("none", "exact", "fuzzy"),
        default="exact",
        help="raw-text deduplication mode (default: exact; fuzzy uses compact sketches)",
    )
    ap.add_argument(
        "--cache-dir",
        default=None,
        help="preprocessing cache root (default: <out_dir>/preprocess-cache)",
    )
    ap.add_argument(
        "--no-cache",
        action="store_true",
        help="disable incremental raw-text preprocessing cache",
    )
    ap.add_argument("--no-checkpointing", action="store_true")
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument(
        "--stage",
        default=None,
        help="'long' runs the NoPE extrapolation probe after training",
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    cfg = load_config(args.config)
    cfg = _apply_overrides(cfg, args)
    steps = args.steps or cfg.train.steps
    preprocess_workers = resolve_preprocess_workers(args.workers)
    cache_dir = None if args.no_cache else (args.cache_dir or str(Path(cfg.train.out_dir) / "preprocess-cache"))

    device = torch.device(args.device) if args.device else resolve_device(cfg.train.device)
    pc = count_params(cfg)
    print(f"config {cfg.name}: {pc.total / 1e6:.1f}M params, "
          f"{pc.activated / 1e6:.1f}M activated, device {device}")

    if args.shards is None:
        print(
            f"preprocessing workers: {preprocess_workers}; dedupe: {args.dedupe}; "
            f"cache: {cache_dir or 'disabled'}"
        )
    dataset = build_dataset(
        cfg,
        n_docs=args.docs,
        text_dirs=tuple(args.text_dir),
        jsonl_paths=tuple(args.jsonl),
        shards=args.shards,
        text_key=args.text_key,
        workers=preprocess_workers,
        dedupe_mode=args.dedupe,
        cache_dir=cache_dir,
    )
    origin = (
        f"shards {args.shards}" if args.shards
        else ", ".join([*args.text_dir, *args.jsonl]) or
        (", ".join(cfg.train.data.sources) if cfg.train.data.sources else "synthetic")
    )
    print(
        f"dataset: {len(dataset)} packed sequences of {dataset.seq_len} tokens "
        f"from {origin}"
    )

    model = Kimi3ForCausalLM(cfg)
    trainer = Trainer(
        cfg,
        model,
        dataset,
        device=device,
        log_path=args.log or Path(cfg.train.out_dir) / "metrics.jsonl",
    )
    trainer.train(steps)

    losses = trainer.metrics.smoothed("loss", window=5)
    if len(losses) >= 2:
        print(f"smoothed loss: {losses[0]:.4f} -> {losses[-1]:.4f}")

    if args.out:
        trainer.save(args.out)
        print(f"saved checkpoint to {args.out}")

    if args.stage == "long":
        from kimi3.eval.needle import run_extrapolation_probe

        result = run_extrapolation_probe(trainer)
        print(f"NoPE extrapolation probe: {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
