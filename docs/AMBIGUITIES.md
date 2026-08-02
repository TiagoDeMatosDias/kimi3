# Inferred configuration fields

Table 1 of the paper pins most of the K3 architecture but is silent on several
shapes. Each default below is recorded here with its evidence and the effect of
changing it, so none of them is a guess buried in code — every one is a one-line
config change.

The test of a good reconstruction is that the analytic counter reproduces the
paper's own headline numbers. It does:

| Quantity | Counter | Paper | Error |
|---|---|---|---|
| Total parameters | 2.778 T | 2.78 T | 0.064 % |
| Activated per token | 104.108 B | 104.2 B | 0.088 % |
| Vision tower | 400.863 M | 401 M | 0.034 % |

## Backbone

**`kda.alpha_rank = 512`** — Eq. 2 gives the decay logits as `z = W_α↑ W_α↓ x +
b_α`, an explicitly low-rank projection, but never states the rank. 512 (of a
12288-wide key dimension) is chosen because it is the value that makes the
activated count land on 104.2 B. At rank 128 the counter gives 103.6 B (0.58 %
low); at 512 it gives 104.11 B (0.09 %). Since every other contributor to the
activated count is fixed by Table 1, this is the residual the paper's own number
implies.

**`kda.num_heads = 96`, `head_dim_k = head_dim_v = 128`** — Table 1 gives 96
attention heads without saying whether KDA and MLA share the count. Kimi Linear
(ref [63]), which KDA extends, pairs its linear-attention heads with the global
layers. 96 × 128 = 12288 also keeps the per-layer projections square with MLA's.

**`kda.conv_kernel = 4`** — the ShortConv width in Kimi Linear and GDN. Affects
~150 K parameters per layer; immaterial to the totals, material to the kernel.

**`kda.chunk_size = 64`, `tile_size = 16`** — the paper names the 16-token
secondary tile directly (section 2.1.1, Figure 3b). 64 is the standard chunk
width for chunkwise linear attention and gives four tiles per chunk.

**`mla.q_lora_rank = 1536`, `kv_lora_rank = 512`, head dims 128** — DeepSeek-V2
MLA values, which the paper cites as its source (ref [28]) and which K2 and K2.5
inherited. All RoPE-carrying dimensions are removed: K3 is NoPE throughout
(section 2.1.2), so there is no decoupled `qk_rope_head_dim`.

**`dense_ffn_hidden = 18432`** — Table 1 says one dense layer but not its width.
K2 used 18432 at the same model dimension.

**`moe.shared_hidden = 3072`** — Table 1 lists a single "MoE Hidden Dimension per
Expert". The shared experts are full-width in their input/output (`d`), and the
same hidden width is the natural reading.

## Attention Residuals

**`attn_res.granularity = "sublayer"` with a 12-decoder-layer block** — this
looks like a conflict and is not. Figure 2 draws a residual arrow from *each*
module (KDA, Gated MLA, Stable LatentMoE), implying sublayer granularity, while
section 2.2 says K3 partitions "its layers into 8 blocks with 12-layer size,
giving a partial final block and 9 total blocks when counting the embedding
layer" — and 93/12 → 8 blocks only if a "layer" is a decoder layer, not a
sublayer. Both statements hold simultaneously if reads and writes happen per
sublayer while the block partition counts decoder layers: a block is 12 decoder
layers = 24 sublayers. `granularity: layer` remains available as a knob.

## Vision

**`vit.dim = 1152` (12 heads × 96), `mlp_hidden = 4128`** — Table 1 fixes 27
layers, patch size 14, 12 attention heads, and 401 M parameters, which leaves one
degree of freedom. 1152 is the standard width for a 12-head ViT of this class;
`mlp_hidden` is then solved to hit 401 M, landing at 400.86 M.

**Factorised attention adds no parameters** — section 2.4 states images and
videos are processed "with fully shared parameters, as in MoonViT-3D", so the
spatial and temporal passes reuse one projection set rather than each carrying
its own. Counting separate projections overshoots 401 M by 18 %.

## Reporting conventions

**The MTP module and vision tower are excluded from the 2.78 T headline.** Table
1 lists "Number of MTP Layers" and "Total Parameters of ViT" as their own rows,
matching DeepSeek-V3's convention of reporting the MTP module separately. Adding
the MTP block (30.1 B) to the backbone would put the total at 2.809 T, past the
stated 2.78 T; excluding it lands at 2.778 T.

**Embeddings are tied.** Untied output embeddings would add 1.15 B to both the
total and the activated count, pushing activated to 105.3 B.
