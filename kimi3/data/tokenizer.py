"""Tokenisation.

The nano rung uses a byte-level tokenizer so the whole stack runs with no
downloads and no external dependency, while still reserving the XTML control
tokens the post-training chat template needs (appendix F).  Larger rungs plug in
a HuggingFace tokenizer through the same interface.
"""

from __future__ import annotations

from typing import Iterable, Protocol

__all__ = ["Tokenizer", "ByteTokenizer", "SPECIAL_TOKENS", "build_tokenizer"]

#: Reserved ids above the 256 byte values.  The XTML markers are real tokens, not
#: text: every structural boundary being a single token is what removes
#: tokenisation ambiguity at element edges and makes constrained decoding cheap
#: (appendix F).
SPECIAL_TOKENS: dict[str, int] = {
    "<pad>": 256,
    "<bos>": 257,
    "<eos>": 258,
    "[open]": 259,
    "[sep]": 260,
    "[close]": 261,
    "[end_of_msg]": 262,
}

MIN_VOCAB = max(SPECIAL_TOKENS.values()) + 1


class Tokenizer(Protocol):
    vocab_size: int
    pad_id: int
    bos_id: int
    eos_id: int

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]: ...
    def decode(self, ids: Iterable[int]) -> str: ...


class ByteTokenizer:
    """UTF-8 bytes plus the reserved control tokens."""

    def __init__(self, vocab_size: int = 512):
        if vocab_size < MIN_VOCAB:
            raise ValueError(f"vocab_size must be at least {MIN_VOCAB}")
        self.vocab_size = vocab_size
        self.specials = dict(SPECIAL_TOKENS)
        self.pad_id = self.specials["<pad>"]
        self.bos_id = self.specials["<bos>"]
        self.eos_id = self.specials["<eos>"]
        self._by_id = {v: k for k, v in self.specials.items()}
        self._special_keys = tuple(sorted(self.specials, key=len, reverse=True))

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        # Ordinary corpus text almost never contains XTML spellings.  Encoding
        # the whole string in one C-level operation avoids a Python loop over
        # every Unicode character while preserving the exact byte-level output.
        if not any(key in text for key in self._special_keys):
            ids = list(text.encode("utf-8"))
            if add_bos:
                ids.insert(0, self.bos_id)
            if add_eos:
                ids.append(self.eos_id)
            return ids

        ids: list[int] = [self.bos_id] if add_bos else []
        i = 0
        # Longest-match the literal special-token spellings so serialized XTML
        # round-trips to single tokens.
        while i < len(text):
            for key in self._special_keys:
                if key.startswith("<") or key.startswith("["):
                    if text.startswith(key, i):
                        ids.append(self.specials[key])
                        i += len(key)
                        break
            else:
                ids.extend(text[i].encode("utf-8"))
                i += 1
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        out: list[str] = []
        buf = bytearray()
        for i in ids:
            i = int(i)
            if i in self._by_id:
                if buf:
                    out.append(buf.decode("utf-8", errors="replace"))
                    buf = bytearray()
                name = self._by_id[i]
                if name not in ("<pad>", "<bos>", "<eos>"):
                    out.append(name)
            elif 0 <= i < 256:
                buf.append(i)
        if buf:
            out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)

    def __repr__(self) -> str:
        return f"ByteTokenizer(vocab_size={self.vocab_size})"


class HFTokenizer:
    """Thin adapter over ``tokenizers`` / ``transformers`` for the larger rungs."""

    def __init__(self, path: str, vocab_size: int | None = None):
        try:
            from tokenizers import Tokenizer as _HF
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pip install 'kimi3[hf]' to use the HF tokenizer") from exc
        self._tok = _HF.from_file(path)
        self.vocab_size = vocab_size or self._tok.get_vocab_size()
        self.pad_id = SPECIAL_TOKENS["<pad>"]
        self.bos_id = SPECIAL_TOKENS["<bos>"]
        self.eos_id = SPECIAL_TOKENS["<eos>"]

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = self._tok.encode(text).ids
        if add_bos:
            ids = [self.bos_id, *ids]
        if add_eos:
            ids = [*ids, self.eos_id]
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        return self._tok.decode(list(ids))


def build_tokenizer(data_cfg, vocab_size: int) -> Tokenizer:
    if data_cfg.tokenizer == "bytes":
        return ByteTokenizer(vocab_size)
    if data_cfg.tokenizer_path is None:
        # No tokenizer file available: fall back to bytes so the pipeline still
        # runs end to end rather than failing at data-loading time.
        return ByteTokenizer(max(vocab_size, MIN_VOCAB))
    return HFTokenizer(data_cfg.tokenizer_path, vocab_size)
