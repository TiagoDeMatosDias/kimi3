#!/usr/bin/env python3
"""Export a Claude Code transcript JSONL to a plain-text corpus for kimi3.

Claude Code session transcripts -- the ``*.jsonl`` files under
``~/.claude/projects/<project-slug>/`` -- are event streams, not document
corpora: every line is a record typed by ``type`` (``user``, ``assistant``,
``system``, ``mode``, ``file-history-*``, ...) and none of them carries a
plain ``text`` document field.  This script walks a transcript in order and
writes one document per content item so the result can be fed to
``--text-dir``.

What is kept, in transcript order:
  - user messages whose ``message.content`` is a string
  - assistant ``text`` content blocks (the replies; ``thinking`` is excluded
    because it is private chain-of-thought -- pass ``--include-thinking`` to
    keep it)
  - ``tool_result`` blocks inside user records (file contents and command
    output); the tool call itself is dropped, only its result is kept

What is dropped: system / mode / permission-mode / ai-title / last-prompt /
attachment / file-history-* records, assistant ``tool_use`` request stubs,
and assistant ``thinking`` blocks (unless requested).

Each document gets a leading role tag (``[user]`` / ``[assistant]`` /
``[tool_result]``) so the model can learn the transcript structure.
Duplicates and short/low-quality documents are removed downstream by
``kimi3.data.sources.iter_documents`` during training.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

DEFAULT_MAX_TOOL_RESULT = 16384  # one file dump dominates nothing


def _tool_result_text(content) -> str:
    """Normalise a ``tool_result`` ``content`` field to a single string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for blk in content:
            if not isinstance(blk, dict):
                continue
            if blk.get("type") == "text" and isinstance(blk.get("text"), str):
                parts.append(blk["text"])
        return "\n".join(parts)
    return ""


def export_transcript(path: Path, *, include_thinking: bool = False,
                      max_tool_result: int = DEFAULT_MAX_TOOL_RESULT):
    """Yield ``(role, text)`` documents in transcript order."""
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            rtype = rec.get("type")
            msg = rec.get("message") or {}

            if rtype == "user":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    yield "user", content.strip()
                elif isinstance(content, list):
                    # user records with list content carry tool_results
                    for blk in content:
                        if isinstance(blk, dict) and blk.get("type") == "tool_result":
                            text = _tool_result_text(blk.get("content"))
                            if text.strip():
                                yield "tool_result", text.strip()[:max_tool_result]

            elif rtype == "assistant":
                content = msg.get("content")
                if not isinstance(content, list):
                    continue
                for blk in content:
                    if not isinstance(blk, dict):
                        continue
                    kind = blk.get("type")
                    if kind == "text" and isinstance(blk.get("text"), str) and blk["text"].strip():
                        yield "assistant", blk["text"].strip()
                    elif kind == "thinking" and include_thinking:
                        thought = blk.get("thinking")
                        if isinstance(thought, str) and thought.strip():
                            yield "thinking", thought.strip()

            # everything else (system, mode, file-history-*, ...) is dropped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl", help="Claude Code transcript JSONL")
    ap.add_argument("--out", default=None, help="output directory (default: <jsonl>.corpus)")
    ap.add_argument("--include-thinking", action="store_true",
                    help="also keep assistant thinking blocks")
    ap.add_argument("--max-tool-result", type=int, default=DEFAULT_MAX_TOOL_RESULT,
                    help="truncate each tool result to this many chars")
    args = ap.parse_args()

    src = Path(args.jsonl)
    if not src.exists():
        print(f"no such file: {src}", file=sys.stderr)
        return 1
    out = Path(args.out) if args.out else src.with_suffix(".corpus")
    out.mkdir(parents=True, exist_ok=True)

    counts = {"user": 0, "assistant": 0, "tool_result": 0, "thinking": 0}
    total_chars = 0
    for i, (role, text) in enumerate(
        export_transcript(src, include_thinking=args.include_thinking,
                          max_tool_result=args.max_tool_result)
    ):
        (out / f"doc-{i:06d}.txt").write_text(f"[{role}]\n{text}\n", encoding="utf-8")
        counts[role] += 1
        total_chars += len(text)

    print(f"wrote {sum(counts.values())} documents to {out}:")
    for role, n in counts.items():
        print(f"  [{role}] {n}")
    print(f"  total chars: {total_chars:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
