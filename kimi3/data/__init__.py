"""Data pipeline: tokenisation, sources, packing, and the context curriculum."""

from kimi3.data.curriculum import ContextCurriculum
from kimi3.data.packing import PackedBatch, pack_documents
from kimi3.data.sources import SyntheticSource, TextDirectorySource, iter_documents
from kimi3.data.tokenizer import ByteTokenizer, SPECIAL_TOKENS, build_tokenizer

__all__ = [
    "ByteTokenizer",
    "ContextCurriculum",
    "PackedBatch",
    "SPECIAL_TOKENS",
    "SyntheticSource",
    "TextDirectorySource",
    "build_tokenizer",
    "iter_documents",
    "pack_documents",
]
