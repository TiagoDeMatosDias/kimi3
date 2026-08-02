# Demos

Five things you can run. No arguments needed, no GPU, no network.

```bash
python3 demos/1_complete.py         # make it write code
python3 demos/2_watch_it_learn.py   # the same prompt at 800, 1400, 3000 steps
python3 demos/3_data_matters.py     # real corpus vs synthetic filler
python3 demos/4_inside_k3.py        # the architecture, measured on a live forward pass
python3 demos/5_scale_ladder.py     # this model -> the paper's, same code
```

## What the model is, and is not

19.8M parameters, 8.7M active per token, byte-level (512-symbol vocabulary),
trained 3,000 steps on Python source and documentation.

It **continues text**. It does not follow instructions, answer questions, or hold
a conversation — there is no instruction tuning here, and at this size there would
be nothing worth tuning. Prompt it with `def ` and you get a function signature;
prompt it with "what does this do?" and you get a plausible continuation of that
question.

Expect roughly two thirds of generated first lines to parse as Python. Measured
over 480 generations: **0.7021**, against **0.8182** for the training corpus
itself — so it reaches 86 % of its own ceiling, and is significantly below it.

## Suggested order

**`1_complete.py`** is the one to run first. Try the same prompt at
`--temperature 0.3` and `--temperature 1.3` to see the sampling trade-off
directly.

**`3_data_matters.py`** compares two models that are identical except for their
training data. The filler-trained model has the lower training loss (0.4475 vs
2.5925) and performs at chance on real text. This demonstrates that a falling
training loss does not by itself indicate a useful model.

It also shows why a dictionary word-rate metric is not a quality measure: the
filler model scores about 0.99, higher than real Python source, because every
token it emits is an ordinary English word and none of it is code.

**`4_inside_k3.py`** prints the mechanisms that distinguish K3 from a standard
transformer: the 3:1 KDA/MLA schedule, zero positional parameters, latent-space
experts, and lower-bounded forget gates, all read off a live forward pass. Each
is also asserted in `tests/`.

## Checkpoints

The five checkpoints the demos use ship in `checkpoints/`, so everything here
runs straight from a clone. They are inference-only: weights in fp16, about
43 MB each, with the optimizer state stripped out.

| File | What it is |
|---|---|
| `nano-3000.pt` | the main model, 3,000 steps |
| `nano-1400.pt`, `nano-800.pt` | earlier points in the same run |
| `p5-real-300.pt` | 300 steps on the curated corpus |
| `p5-filler-300.pt` | 300 steps on synthetic filler |

They cannot resume training. The full training checkpoints are 224 MB each —
139 MB of that is Muon and AdamW state — which is above GitHub's 100 MB per-file
limit, so they stay under `runs/` and are git-ignored. Regenerate the published
set from them with:

```bash
python3 scripts/export_demo_checkpoints.py --out checkpoints/
```

fp16 costs nothing measurable here: across six prompts, five generations are
byte-identical to fp32 and the parser-valid rate is the same, because rounding at
this magnitude sits well below the noise of sampling at temperature 0.7.

To train the checkpoints yourself instead:

```bash
# any directory of shards in the documented format works; see
# kimi3/data/packing.py::PackedDataset.from_shards for the contract
python3 scripts/extend_training.py --shards /path/to/shards \
    --chunk 800 --target 3000
```

The corpus these checkpoints were trained on was built by a separate pipeline
that is not part of this repository. Any shard directory carrying `shard-*.npy`,
`docids-*.npy` and a `manifest.json` will do.
