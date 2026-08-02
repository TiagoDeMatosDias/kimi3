"""Unified paged cache for hybrid KDA-MLA attention (paper section 5.4.1).

The two cache types in K3 could hardly be less alike.  An MLA layer's KV cache
grows with sequence length and is paged per token; a KDA layer's recurrent state
is *fixed* in size, with a single copy per request.  Maintaining a separate
manager for each would duplicate the allocation, eviction, and transfer logic
three times over.

So KDA states are packed into the same paged block pool as the MLA KV, with pages
of both kinds normalised to the same byte size.  One implementation of
allocation, eviction, and transfer serves both.

Within a page, the states of all heads are stored contiguously head by head, so
each head's byte stream is self-contained and becomes the minimal unit of
cross-node transfer.  Under prefill/decode disaggregation the two sides may run
different tensor-parallel degrees; with this layout the re-layout happens on the
transfer path with zero GPU-side reshuffling.

The asymmetry between the two page kinds turned out to be useful during
development: because their contents are structured so differently, any
type-confused access yields obvious garbage rather than plausible-looking data --
a zero-overhead sanity check on the pooled layout.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import torch
from torch import Tensor

__all__ = ["PageKind", "Page", "PagePool", "PagedCache"]


class PageKind(str, Enum):
    MLA_KV = "mla_kv"
    KDA_STATE = "kda_state"


@dataclass
class Page:
    ident: int
    kind: PageKind
    data: Tensor
    #: Requests currently referencing this page.
    refcount: int = 0
    #: Tokens written so far (MLA pages fill incrementally).
    filled: int = 0

    def is_full(self, tokens_per_page: int) -> bool:
        return self.filled >= tokens_per_page


@dataclass
class PagePool:
    """One free list for both page kinds -- the whole point of the unification."""

    page_bytes: int
    n_pages: int
    device: torch.device | str = "cpu"
    dtype: torch.dtype = torch.float32
    pages: dict[int, Page] = field(default_factory=dict)
    free: list[int] = field(default_factory=list)
    _next: int = 0

    def __post_init__(self) -> None:
        self.free = list(range(self.n_pages))

    @property
    def elements_per_page(self) -> int:
        return self.page_bytes // torch.finfo(self.dtype).bits * 8

    def allocate(self, kind: PageKind) -> Page:
        if not self.free:
            raise MemoryError("page pool exhausted")
        ident = self.free.pop(0)
        page = Page(
            ident=ident,
            kind=kind,
            data=torch.zeros(self.elements_per_page, dtype=self.dtype, device=self.device),
            refcount=1,
        )
        self.pages[ident] = page
        return page

    def release(self, ident: int) -> None:
        page = self.pages.get(ident)
        if page is None:
            return
        page.refcount -= 1
        if page.refcount <= 0:
            del self.pages[ident]
            self.free.append(ident)

    def retain(self, ident: int) -> None:
        self.pages[ident].refcount += 1

    def utilisation(self) -> float:
        return 1.0 - len(self.free) / max(1, self.n_pages)


def pack_heads(state: Tensor) -> Tensor:
    """Lay a ``(heads, dk, dv)`` state out head by head, contiguously.

    Each head's slice is then a self-contained byte stream -- the minimal unit of
    cross-node transfer when prefill and decode run at different TP degrees.
    """
    return state.reshape(state.shape[0], -1).contiguous().reshape(-1)


def unpack_heads(flat: Tensor, heads: int, dk: int, dv: int) -> Tensor:
    return flat[: heads * dk * dv].reshape(heads, dk, dv)


def head_slice(flat: Tensor, head: int, dk: int, dv: int) -> Tensor:
    """Extract one head's byte stream without touching the others."""
    n = dk * dv
    return flat[head * n : (head + 1) * n]


@dataclass
class PagedCache:
    """Per-request view over the shared pool."""

    pool: PagePool
    tokens_per_page: int = 512
    mla_pages: list[int] = field(default_factory=list)
    kda_pages: dict[int, int] = field(default_factory=dict)   # layer -> page id
    length: int = 0

    def append_mla(self, n_tokens: int) -> None:
        remaining = n_tokens
        while remaining > 0:
            if not self.mla_pages or self.pool.pages[self.mla_pages[-1]].is_full(
                self.tokens_per_page
            ):
                self.mla_pages.append(self.pool.allocate(PageKind.MLA_KV).ident)
            page = self.pool.pages[self.mla_pages[-1]]
            take = min(remaining, self.tokens_per_page - page.filled)
            page.filled += take
            remaining -= take
        self.length += n_tokens

    def store_kda(self, layer: int, state: Tensor) -> None:
        if layer not in self.kda_pages:
            self.kda_pages[layer] = self.pool.allocate(PageKind.KDA_STATE).ident
        page = self.pool.pages[self.kda_pages[layer]]
        flat = pack_heads(state)
        page.data[: flat.numel()] = flat
        page.filled = 1

    def load_kda(self, layer: int, heads: int, dk: int, dv: int) -> Tensor:
        page = self.pool.pages[self.kda_pages[layer]]
        return unpack_heads(page.data, heads, dk, dv)

    def release(self) -> None:
        for ident in self.mla_pages:
            self.pool.release(ident)
        for ident in self.kda_pages.values():
            self.pool.release(ident)
        self.mla_pages.clear()
        self.kda_pages.clear()
        self.length = 0

    def page_ids(self) -> list[int]:
        return [*self.mla_pages, *self.kda_pages.values()]
