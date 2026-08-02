r"""KDA-aware prefix caching (paper section 5.4.1).

Block-hash prefix caching reuses a KV cache at the granularity of one physical
block: only complete blocks are hashed, so only block-aligned prefixes are
reusable.  That coupling breaks down in K3.

Hash matching wants one block size shared by every layer, and a prefix hit is
reusable only if the *KDA state at the hit boundary* has been persisted.  A KDA
layer keeps one large recurrent state per sequence rather than per-token entries,
so state snapshots are affordable only at sparse boundaries -- the shared block
would therefore have to be 1024-6144 tokens, dragging the hash granularity along
with it, even though MLA's per-token entries would tolerate much finer blocks.
At that coarse granularity caching is nearly useless: requests shorter than one
block can never be reused, and chunked prefill exports no cacheable prefix until
it crosses a full block boundary.

The fix is to decouple the two granularities:

* **Prefix hashing** runs on fine *hash blocks* (512 tokens) inside the MLA pages.
* **Alignment runs the other way for KDA**: checkpoints of the recurrent state
  are saved only at a sparse subset of MLA's hash endpoints -- the only positions
  a lookup can ever reference.

Lookup is then two-stage: match whole physical blocks by chained hash and, at the
first missing block, fall back to the hash endpoints inside it so partially
filled pages stay hittable; then require a KDA checkpoint at the candidate
boundary in *every* KDA cache group.  The hit is the longest boundary satisfying
both stages -- always a multiple of the hash block, never required to be a
multiple of the physical block.

Three consistency rules, each fixing a concrete failure mode of sharing partially
filled blocks:

1. All cache groups draw from one shared free list, so allocating a private copy
   for one group cannot evict a block another group has just hit.
2. A block allocated or registered within the current step executes its copy on
   the GPU immediately before the forward pass, so it would hand the previous
   owner's bytes to a reader; such blocks are excluded from matching until their
   copies land.
3. A checkpoint can restore a request only if it exists in every KDA group, so
   evicting one group's checkpoint atomically invalidates its siblings -- a
   checkpoint is either hittable in every group or in none.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

__all__ = ["PrefixCache", "HashBlock", "lookup_result", "LookupResult"]


def chained_hash(previous: str, tokens: list[int]) -> str:
    """Hash covering all preceding hash blocks, so matching an endpoint certifies
    the whole prefix up to it."""
    h = hashlib.sha256(previous.encode())
    h.update(",".join(map(str, tokens)).encode())
    return h.hexdigest()


@dataclass
class HashBlock:
    """One 512-token hash endpoint inside a physical block."""

    digest: str
    end_token: int
    physical_block: int
    #: Registered blocks whose GPU copy has not yet landed are unmatchable.
    ready: bool = True


@dataclass
class LookupResult:
    matched_tokens: int
    physical_blocks: list[int] = field(default_factory=list)
    kda_checkpoint: int | None = None

    @property
    def hit(self) -> bool:
        return self.matched_tokens > 0


def lookup_result(matched: int, blocks: list[int], checkpoint: int | None) -> LookupResult:
    return LookupResult(matched, blocks, checkpoint)


@dataclass
class PrefixCache:
    hash_block_tokens: int = 512
    physical_block_tokens: int = 6144
    #: Number of independent KDA cache groups a checkpoint must exist in.
    n_kda_groups: int = 1

    index: dict[str, HashBlock] = field(default_factory=dict)
    #: ``group -> set of token boundaries with a persisted KDA checkpoint``.
    kda_checkpoints: dict[int, set[int]] = field(default_factory=dict)
    free_list: list[int] = field(default_factory=list)
    _next_block: int = 0

    def __post_init__(self) -> None:
        for g in range(self.n_kda_groups):
            self.kda_checkpoints.setdefault(g, set())

    @property
    def hash_blocks_per_physical(self) -> int:
        return self.physical_block_tokens // self.hash_block_tokens

    # -- registration --------------------------------------------------------

    def allocate_block(self) -> int:
        """Rule 1: one shared free list across every cache group."""
        if self.free_list:
            return self.free_list.pop(0)
        ident = self._next_block
        self._next_block += 1
        return ident

    def register(self, tokens: list[int], *, ready: bool = True) -> list[str]:
        """Index every complete hash block of a prefix."""
        digests: list[str] = []
        previous = ""
        block = self.allocate_block()
        for i in range(0, len(tokens) - self.hash_block_tokens + 1, self.hash_block_tokens):
            chunk = tokens[i : i + self.hash_block_tokens]
            previous = chained_hash(previous, chunk)
            end = i + self.hash_block_tokens
            if end % self.physical_block_tokens == 0 and end < len(tokens):
                block = self.allocate_block()
            self.index[previous] = HashBlock(previous, end, block, ready=ready)
            digests.append(previous)
        return digests

    def mark_ready(self, digest: str) -> None:
        """Rule 2: a block becomes matchable only once its copy has landed."""
        if digest in self.index:
            self.index[digest].ready = True

    def persist_kda_checkpoint(self, boundary: int, *, groups: list[int] | None = None) -> None:
        if boundary % self.hash_block_tokens != 0:
            raise ValueError(
                f"KDA checkpoints may only sit on hash-block boundaries; got {boundary}"
            )
        for g in groups if groups is not None else range(self.n_kda_groups):
            self.kda_checkpoints[g].add(boundary)

    def evict_kda_checkpoint(self, boundary: int) -> None:
        """Rule 3: eviction from one group atomically invalidates its siblings."""
        for group in self.kda_checkpoints.values():
            group.discard(boundary)

    def checkpoint_available(self, boundary: int) -> bool:
        return all(boundary in g for g in self.kda_checkpoints.values())

    # -- lookup --------------------------------------------------------------

    def lookup(self, tokens: list[int]) -> LookupResult:
        """Two-stage lookup returning the longest jointly satisfiable boundary."""
        previous = ""
        candidates: list[tuple[int, int]] = []      # (end_token, physical_block)

        for i in range(0, len(tokens) - self.hash_block_tokens + 1, self.hash_block_tokens):
            chunk = tokens[i : i + self.hash_block_tokens]
            previous = chained_hash(previous, chunk)
            entry = self.index.get(previous)
            if entry is None or not entry.ready:
                break                                # stage 1 stops at the first miss
            candidates.append((entry.end_token, entry.physical_block))

        # Stage 2: walk back to the deepest boundary with a checkpoint everywhere.
        for end, _block in reversed(candidates):
            if self.checkpoint_available(end):
                seen: list[int] = []
                for boundary, block in candidates:
                    if boundary <= end and block not in seen:
                        seen.append(block)
                return LookupResult(end, seen, end)
        return LookupResult(0, [], None)

    # -- accounting ----------------------------------------------------------

    def recompute_saved(self, result: LookupResult, total_tokens: int) -> int:
        """Tokens the request skips re-prefilling thanks to the hit."""
        return max(0, min(result.matched_tokens, total_tokens))

    def stats(self) -> dict[str, float]:
        return {
            "hash_blocks": float(len(self.index)),
            "hash_block_tokens": float(self.hash_block_tokens),
            "physical_block_tokens": float(self.physical_block_tokens),
            "hash_blocks_per_physical": float(self.hash_blocks_per_physical),
            "kda_groups": float(self.n_kda_groups),
        }
