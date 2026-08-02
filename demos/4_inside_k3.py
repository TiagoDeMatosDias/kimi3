#!/usr/bin/env python3
"""The paper's machinery, running on a real forward pass.

    python3 demos/4_inside_k3.py

Kimi K3 is not a transformer with different hyperparameters. This prints the
four mechanisms that make it a different architecture, measured on an actual
batch rather than described:

* **3:1 hybrid attention** -- three Kimi Delta Attention layers per Gated MLA
  layer, with a trailing global one so the last layer always attends globally.
* **No positional encoding at all.** The claim is easy to state and easy to get
  wrong, so it is checked by name over every parameter in the model.
* **Stable LatentMoE** -- experts operate in a latent space of half the model
  width, and only a handful run per token.
* **Lower-bounded forget gates** -- KDA's decay is squashed so a head cannot
  saturate to zero and lose its state.
"""

from __future__ import annotations

import torch

from _shared import load, nano_config, rule

from kimi3.config import count_params


def main() -> int:
    cfg = nano_config()
    model, tok = load("3000")
    pc = count_params(cfg)

    rule("what was built")
    print(f"  total parameters      {pc.total/1e6:>10.1f} M")
    print(f"  active per token      {pc.activated/1e6:>10.1f} M   "
          f"({100*pc.activated/pc.total:.0f} % of the model runs for any one token)")
    print(f"  model width           {cfg.model.dim:>10}")
    print(f"  vocabulary            {cfg.model.vocab_size:>10}   byte-level")

    rule("3:1 hybrid attention (paper 2.1)")
    schedule = cfg.model.layer_schedule()
    print(f"  {' '.join('K' if k == 'kda' else 'M' for k in schedule)}")
    kda = sum(1 for k in schedule if k == "kda")
    print(f"  K = Kimi Delta Attention ({kda})   M = Gated MLA ({len(schedule)-kda})")
    print(f"  last layer is {'global (MLA)' if schedule[-1] != 'kda' else 'KDA'}"
          " -- every token can reach every other at least once")

    rule("NoPE: no positional encoding anywhere (paper 2.1.2)")
    suspects = [n for n, _ in model.named_parameters()
                if any(t in n.lower() for t in ("pos", "rope", "rotary", "alibi", "sin", "cos"))]
    print(f"  parameters whose name suggests position: {len(suspects)}  {suspects or ''}")
    print("  position is carried by causal structure and KDA's recurrence, not by an")
    print("  embedding -- which is what lets the context window extend without retraining")

    rule("Stable LatentMoE (paper 2.3)")
    moe = cfg.model.moe
    print(f"  routed experts        {moe.n_routed:>10}")
    print(f"  shared experts        {moe.n_shared:>10}   always on")
    print(f"  active per token      {moe.top_k:>10}   sparsity {moe.n_routed/moe.top_k:.0f}x")
    print(f"  latent width          {moe.latent_dim:>10}   vs model width {cfg.model.dim}")
    print("  experts work in the narrow space; only the shared path is full width")

    rule("KDA forget gates on a real batch (paper 2.1.1, Eq. 5)")
    text = "def parse(config):\n    return config.get('value')\n"
    ids = torch.tensor([tok.encode(text)], dtype=torch.long)
    with torch.no_grad():
        model(ids)
    layer = next(b.attn for b in model.model.layers if hasattr(b.attn, "log_decay"))
    with torch.no_grad():
        h = model.model.embed_tokens(ids)
        decay = layer.log_decay(h).exp()
    print(f"  decay per channel     min {decay.min():.4f}   "
          f"mean {decay.mean():.4f}   max {decay.max():.4f}")
    print(f"  floor is exp(g_min) = {torch.tensor(-5.0).exp():.4f}, so no channel can")
    print("  forget completely -- an unbounded gate saturates and the state dies")

    rule()
    print("Every one of these is asserted in tests/, not just printed here:")
    print("  test_model.py       the 3:1 schedule and the trailing global layer")
    print("  test_mla.py         that no positional parameter exists")
    print("  test_kda.py         the chunkwise form equals the recurrence to 1e-9")
    print("  test_moe.py         the latent routing matches an independent reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
