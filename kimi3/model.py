"""The Kimi K3 backbone.

Assembly of the pieces described in paper section 2, in the order the paper
introduces them:

* a layer schedule of ``[KDA, KDA, KDA, Gated MLA]`` blocks with one extra Gated
  MLA at the end, so the final layer always performs global attention (2.1);
* Block Attention Residuals threaded through every sublayer, replacing the
  sequential residual stream (2.2);
* Stable LatentMoE after each attention layer, with a dense FFN in the leading
  layer only (2.3);
* one multi-token-prediction layer that mirrors a backbone block (4.1.4).

**Text only.**  ``kimi3/vision/`` implements MoonViT-V2 (2.4) and is gated against
the paper's parameter count, but nothing here imports it: this module builds no
vision tower and accepts no image input, so the paper's interleaved text+vision
objective is not what this backbone trains.  The docstring claimed an "optional
native vision pathway" until a reachability audit showed the package was imported
only by its own tests.

Document isolation is threaded through as well: a packed sequence carries
``doc_ids``, from which KDA gets its state-reset mask and MLA gets a
block-diagonal attention mask.  Without it a packed batch would leak information
across document boundaries -- and KDA Context Parallelism would reconstruct the
wrong states.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from kimi3.config import Kimi3Config, ModelConfig
from kimi3.modules.attn_res import AttentionResiduals, AttnResState
from kimi3.modules.kda import KimiDeltaAttention
from kimi3.modules.mla import GatedMLA
from kimi3.modules.moe import DenseFFN, StableLatentMoE
from kimi3.modules.norm import RMSNorm

__all__ = ["Kimi3Model", "Kimi3ForCausalLM", "Kimi3Block", "ModelOutput"]


@dataclass
class ModelOutput:
    logits: Tensor
    loss: Tensor | None = None
    lm_loss: Tensor | None = None
    mtp_loss: Tensor | None = None
    hidden: Tensor | None = None
    router_outputs: list = None  # type: ignore[assignment]


def doc_masks(doc_ids: Tensor | None, seq_len: int, device) -> tuple[Tensor | None, Tensor | None]:
    """Turn per-token document ids into the two masks the backbone needs.

    Returns ``(reset_mask, attn_mask)``: a ``(B, T)`` boolean marking each
    document's first token for KDA, and a ``(B, 1, T, T)`` boolean allowing
    attention only within a document for MLA.
    """
    if doc_ids is None:
        return None, None
    reset = torch.ones_like(doc_ids, dtype=torch.bool)
    reset[:, 1:] = doc_ids[:, 1:] != doc_ids[:, :-1]
    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=device).tril()
    return reset, (same_doc & causal).unsqueeze(1)


class Kimi3Block(nn.Module):
    """One decoder layer: an attention sublayer followed by a feed-forward one."""

    def __init__(self, cfg: ModelConfig, layer_idx: int, kind: str, *, dense_ffn: bool):
        super().__init__()
        self.layer_idx = layer_idx
        self.kind = kind
        self.attn_norm = RMSNorm(cfg.dim, cfg.rms_norm_eps)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.rms_norm_eps)
        if kind == "kda":
            self.attn = KimiDeltaAttention(cfg.dim, cfg.kda, layer_idx=layer_idx,
                                           eps=cfg.rms_norm_eps)
        else:
            self.attn = GatedMLA(cfg.dim, cfg.mla, layer_idx=layer_idx,
                                 eps=cfg.rms_norm_eps)
        self.ffn = (
            DenseFFN(cfg.dim, cfg.dense_ffn_hidden, cfg.moe)
            if dense_ffn
            else StableLatentMoE(cfg.dim, cfg.moe, eps=cfg.rms_norm_eps)
        )

    def attend(
        self,
        h: Tensor,
        *,
        reset_mask: Tensor | None,
        attn_mask: Tensor | None,
        cache=None,
    ) -> Tensor:
        x = self.attn_norm(h)
        if self.kind == "kda":
            out, _ = self.attn(x, reset_mask=reset_mask, cache=cache)
            return out
        return self.attn(x, attn_mask=attn_mask, cache=cache)

    def feed_forward(self, h: Tensor):
        return self.ffn(self.ffn_norm(h))


class Kimi3Model(nn.Module):
    """Embedding, layer stack, Attention Residuals, final norm."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.dim)
        schedule = cfg.layer_schedule()
        self.layer_kinds = schedule
        self.layers = nn.ModuleList(
            Kimi3Block(cfg, i, kind, dense_ffn=i < cfg.n_dense_layers)
            for i, kind in enumerate(schedule)
        )
        self.norm = RMSNorm(cfg.dim, cfg.rms_norm_eps)

        if cfg.attn_res.enabled:
            per_layer = 2 if cfg.attn_res.granularity == "sublayer" else 1
            self.attn_res = AttentionResiduals(
                cfg.dim,
                n_units=cfg.n_layers * per_layer,
                block_units=cfg.attn_res.block_size * per_layer,
                eps=cfg.rms_norm_eps,
                full=cfg.attn_res.full,
            )
        else:
            self.attn_res = None

        self.gradient_checkpointing = False
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        std = self.cfg.init_std
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=std)
        # Modules with their own initialisation contract keep it.
        if isinstance(module, KimiDeltaAttention):
            module.reset_parameters()

    def _run(self, fn, *args):
        if self.gradient_checkpointing and self.training:
            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def forward(
        self,
        input_ids: Tensor | None = None,
        *,
        inputs_embeds: Tensor | None = None,
        doc_ids: Tensor | None = None,
        caches: list | None = None,
    ) -> tuple[Tensor, list]:
        if inputs_embeds is None:
            assert input_ids is not None, "one of input_ids / inputs_embeds is required"
            inputs_embeds = self.embed_tokens(input_ids)
        h = inputs_embeds
        b, t, _ = h.shape
        reset_mask, attn_mask = doc_masks(doc_ids, t, h.device)

        router_outputs = []
        if self.attn_res is not None:
            state: AttnResState | None = self.attn_res.init_state(h)
        else:
            state = None

        for i, layer in enumerate(self.layers):
            cache = caches[i] if caches is not None else None
            if state is not None:
                unit = 2 * i if self.cfg.attn_res.granularity == "sublayer" else i
                h_in = self.attn_res.mix(state, unit)
            else:
                h_in = h

            attn_out = self._run(
                lambda x, l=layer, c=cache: l.attend(
                    x, reset_mask=reset_mask, attn_mask=attn_mask, cache=c
                ),
                h_in,
            )

            if state is not None:
                if self.cfg.attn_res.granularity == "sublayer":
                    state = self.attn_res.add_output(state, attn_out)
                    h_in = self.attn_res.mix(state, 2 * i + 1)
                else:
                    h_in = h_in + attn_out
            else:
                h = h + attn_out
                h_in = h

            ffn_out = self._run(lambda x, l=layer: l.feed_forward(x), h_in)
            hidden, router = (ffn_out.hidden, ffn_out.router)
            if router is not None:
                router_outputs.append(router)

            if state is not None:
                if self.cfg.attn_res.granularity == "sublayer":
                    state = self.attn_res.add_output(state, hidden)
                else:
                    state = self.attn_res.add_output(state, attn_out + hidden)
            else:
                h = h + hidden

        if state is not None:
            h = self.attn_res.finalize(state)
        return self.norm(h), router_outputs

    def routers(self):
        for layer in self.layers:
            if isinstance(layer.ffn, StableLatentMoE):
                yield layer.ffn.router

    def update_router_biases(self, group=None) -> None:
        """Apply the deferred Quantile Balancing update on every MoE layer.

        Called once per optimizer step: the bias a batch is routed with is never
        derived from that same batch (paper section 2.3.3).
        """
        for router in self.routers():
            router.update_bias(group=group)


class MTPLayer(nn.Module):
    """Multi-token prediction (Table 1, section 4.1.4).

    One layer that mirrors a backbone block.  It consumes the backbone's hidden
    state at position ``t`` together with the embedding of token ``t+1`` and
    predicts token ``t+2``.  After pre-training this layer is what the EAGLE-3
    draft model is fine-tuned from.
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.h_norm = RMSNorm(cfg.dim, cfg.rms_norm_eps)
        self.e_norm = RMSNorm(cfg.dim, cfg.rms_norm_eps)
        self.proj = nn.Linear(2 * cfg.dim, cfg.dim, bias=False)
        self.block = Kimi3Block(cfg, cfg.n_layers, cfg.mtp.layer_kind, dense_ffn=False)
        self.norm = RMSNorm(cfg.dim, cfg.rms_norm_eps)

    def forward(
        self,
        hidden: Tensor,
        next_embeds: Tensor,
        *,
        reset_mask: Tensor | None = None,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        h = self.proj(torch.cat([self.h_norm(hidden), self.e_norm(next_embeds)], dim=-1))
        h = h + self.block.attend(h, reset_mask=reset_mask, attn_mask=attn_mask)
        h = h + self.block.feed_forward(h).hidden
        return self.norm(h)


class Kimi3ForCausalLM(nn.Module):
    def __init__(self, cfg: Kimi3Config | ModelConfig):
        super().__init__()
        model_cfg = cfg.model if isinstance(cfg, Kimi3Config) else cfg
        self.cfg = model_cfg
        self.model = Kimi3Model(model_cfg)
        self.lm_head = nn.Linear(model_cfg.dim, model_cfg.vocab_size, bias=False)
        if model_cfg.tie_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.mtp = MTPLayer(model_cfg) if model_cfg.mtp.enabled else None
        self._apply_dtype(cfg)

    def _apply_dtype(self, cfg: Kimi3Config | ModelConfig) -> None:
        """Honour ``train.dtype`` so bf16/fp16 configs build that way.

        Without this the model always builds in fp32.  bf16 roughly halves the
        weight footprint (the reason a 999.8M rung fits a 16 GB GPU) and is ~4x
        faster on matmul-bound forward/backward passes.  Only floating-point
        parameters and buffers are cast: the Quantile-Balancing ``histogram``,
        ``token_count`` and ``load`` buffers are integers and must keep their
        exact counts.
        """
        if not isinstance(cfg, Kimi3Config):
            return
        dtype = getattr(cfg.train, "dtype", "float32")
        if dtype == "float32":
            return
        dtype = getattr(torch, dtype)
        for p in self.parameters():
            p.data = p.data.to(dtype)
        for buf in self.buffers():
            if buf.is_floating_point():
                buf.data = buf.data.to(dtype)

    # -- convenience ---------------------------------------------------------

    @property
    def gradient_checkpointing(self) -> bool:
        return self.model.gradient_checkpointing

    def set_gradient_checkpointing(self, value: bool) -> None:
        self.model.gradient_checkpointing = value

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    # -- forward -------------------------------------------------------------

    def forward(
        self,
        input_ids: Tensor,
        *,
        labels: Tensor | None = None,
        doc_ids: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        caches: list | None = None,
        return_hidden: bool = False,
    ) -> ModelOutput:
        hidden, routers = self.model(
            input_ids, inputs_embeds=inputs_embeds, doc_ids=doc_ids, caches=caches
        )
        logits = self.lm_head(hidden)

        loss = lm_loss = mtp_loss = None
        if labels is not None:
            lm_loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            loss = lm_loss
            if self.mtp is not None and input_ids.shape[1] > 2:
                mtp_loss = self._mtp_loss(hidden, input_ids, labels, doc_ids)
                loss = loss + self.cfg.mtp.loss_weight * mtp_loss

        return ModelOutput(
            logits=logits,
            loss=loss,
            lm_loss=lm_loss,
            mtp_loss=mtp_loss,
            hidden=hidden if return_hidden else None,
            router_outputs=routers,
        )

    def _mtp_loss(
        self,
        hidden: Tensor,
        input_ids: Tensor,
        labels: Tensor,
        doc_ids: Tensor | None,
    ) -> Tensor:
        t = input_ids.shape[1]
        reset_mask, attn_mask = doc_masks(
            None if doc_ids is None else doc_ids[:, :-1], t - 1, input_ids.device
        )
        next_embeds = self.model.embed_tokens(input_ids[:, 1:])
        h = self.mtp(
            hidden[:, :-1], next_embeds, reset_mask=reset_mask, attn_mask=attn_mask
        )
        logits = self.lm_head(h)
        return F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
            labels[:, 2:].reshape(-1),
            ignore_index=-100,
        )

    # -- generation ----------------------------------------------------------

    def init_caches(self, batch: int, *, device=None, dtype=torch.float32) -> list:
        caches = []
        for layer in self.model.layers:
            caches.append(layer.attn.init_cache(batch, device=device, dtype=dtype))
        return caches

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        *,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_p: float = 1.0,
        greedy: bool = False,
    ) -> Tensor:
        self.eval()
        device = input_ids.device
        # Caches must match the parameter dtype: KDA's ShortConv concatenates the
        # cached window with the bf16 input, so an fp32 cache breaks conv1d.
        caches = self.init_caches(
            input_ids.shape[0], device=device, dtype=next(self.parameters()).dtype
        )
        out = self(input_ids, caches=caches)
        tokens = input_ids
        for _ in range(max_new_tokens):
            logits = out.logits[:, -1].float()
            if greedy or temperature <= 0:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                if top_p < 1.0:
                    probs = _top_p_filter(probs, top_p)
                nxt = torch.multinomial(probs, 1)
            tokens = torch.cat([tokens, nxt], dim=1)
            out = self(nxt, caches=caches)
        return tokens


def _top_p_filter(probs: Tensor, top_p: float) -> Tensor:
    sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
    cum = sorted_probs.cumsum(dim=-1)
    keep = cum - sorted_probs < top_p
    keep[..., 0] = True
    filtered = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs * keep)
    return filtered / filtered.sum(-1, keepdim=True).clamp_min(1e-9)
