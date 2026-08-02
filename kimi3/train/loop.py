"""The pre-training loop.

Structure follows paper section 3.3: a native multimodal objective in which text
and visual tokens are interleaved in a single next-token-prediction stream from
the start of training, Per-Head Muon with Kimi K2's weight clipping, Quantile
Balancing for MoE load, cosine learning rate with a 1% linear warmup, and weight
decay 0.1 throughout.

Two things happen after every optimizer step that a conventional loop does not
do: the router biases are updated from the histograms accumulated during the
forward passes (deferred by one step, for causality), and the context curriculum
is consulted for a stage transition.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

from kimi3.config import Kimi3Config
from kimi3.data.curriculum import ContextCurriculum
from kimi3.data.packing import PackedBatch, PackedDataset
from kimi3.model import Kimi3ForCausalLM
from kimi3.optim.muon import build_optimizer
from kimi3.optim.schedules import lr_lambda_for
from kimi3.train.metrics import MetricLog, RunningMean, decay_stats, expert_balance

__all__ = ["Trainer", "TrainState"]


@dataclass
class TrainState:
    step: int = 0
    tokens: int = 0
    best_loss: float = float("inf")
    stage_index: int = 0
    history: list = field(default_factory=list)


#: A nano step needs room for weights, optimizer state, and the activations of
#: 186 AttnRes mixes.  Below this, "auto" prefers CPU over an OOM.
MIN_FREE_GPU_BYTES = 1536 * 1024**2


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free > MIN_FREE_GPU_BYTES:
            return torch.device("cuda")
    return torch.device("cpu")


class Trainer:
    def __init__(
        self,
        cfg: Kimi3Config,
        model: Kimi3ForCausalLM | None = None,
        dataset: PackedDataset | None = None,
        *,
        log_path: Path | str | None = None,
        device: torch.device | None = None,
    ):
        self.cfg = cfg
        self.device = device or resolve_device(cfg.train.device)
        self.model = (model or Kimi3ForCausalLM(cfg)).to(self.device)
        self.model.set_gradient_checkpointing(cfg.train.gradient_checkpointing)
        self.dataset = dataset
        self.optimizer = build_optimizer(self.model, cfg.train.optim)
        self.lr_lambda = lr_lambda_for(cfg.train.optim, cfg.train.steps)
        self.base_lrs = [(g["lr"], g.get("adamw_lr", g["lr"])) for g in self.optimizer.param_groups]
        self.curriculum = ContextCurriculum(
            cfg.train.curriculum, cfg.train.curriculum_step_fractions, cfg.train.steps
        )
        self.state = TrainState()
        self.metrics = MetricLog(Path(log_path) if log_path else None)
        self.loss_window = RunningMean(window=max(10, cfg.train.log_every))

    # -- one step ------------------------------------------------------------

    def set_lr(self, step: int) -> float:
        scale = self.lr_lambda(step)
        for group, (lr, adamw_lr) in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = lr * scale
            group["adamw_lr"] = adamw_lr * scale
        return self.cfg.train.optim.lr * scale

    def train_step(self, batches: list[PackedBatch]) -> dict:
        """One optimizer step over ``grad_accum`` micro-batches."""
        cfg = self.cfg.train
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        total_lm = 0.0
        total_mtp = 0.0
        tokens = 0
        for batch in batches:
            batch = batch.to(self.device)
            out = self.model(batch.input_ids, labels=batch.labels, doc_ids=batch.doc_ids)
            loss = out.loss / len(batches)
            loss.backward()
            total_loss += float(out.loss.detach())
            total_lm += float(out.lm_loss.detach()) if out.lm_loss is not None else 0.0
            total_mtp += float(out.mtp_loss.detach()) if out.mtp_loss is not None else 0.0
            tokens += batch.input_ids.numel()

        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.optim.grad_clip)
        )
        lr = self.set_lr(self.state.step)
        self.optimizer.step()

        # Deferred Quantile Balancing update: the bias applied from here on was
        # derived from the batches just consumed, never from the next one.
        self.model.model.update_router_biases()

        self.state.step += 1
        self.state.tokens += tokens
        n = len(batches)
        record = {
            "step": self.state.step,
            "loss": total_loss / n,
            "lm_loss": total_lm / n,
            "mtp_loss": total_mtp / n,
            "lr": lr,
            "grad_norm": grad_norm,
            "tokens": self.state.tokens,
        }
        self.loss_window.add(record["loss"])
        return record

    # -- the loop ------------------------------------------------------------

    def train(self, steps: int | None = None, *, verbose: bool = True) -> MetricLog:
        cfg = self.cfg.train
        assert self.dataset is not None, "Trainer needs a dataset to run train()"
        steps = steps or cfg.steps
        stage = self.curriculum.stage_for_step(0)
        dataset = self._fit_dataset(self.dataset, stage.seq_len)

        for _ in range(steps):
            if self.curriculum.is_transition(self.state.step):
                stage = self.curriculum.stage_for_step(self.state.step)
                dataset = self._fit_dataset(self.dataset, stage.seq_len)
                if verbose:
                    print(f"  [curriculum] {stage}")

            batches = [dataset.batch(cfg.data.micro_batch_size) for _ in range(cfg.data.grad_accum)]
            record = self.train_step(batches)

            if self.state.step % cfg.log_every == 0:
                record.update(expert_balance(self.model))
                record.update(decay_stats(self.model))
                record["loss_smoothed"] = self.loss_window.mean
                record["seq_len"] = stage.seq_len
                self.metrics.log(**record)
                if verbose:
                    print(
                        f"  step {record['step']:>5}  loss {record['loss']:.4f}"
                        f"  smoothed {record['loss_smoothed']:.4f}"
                        f"  lr {record['lr']:.2e}"
                        + (
                            f"  balance {record['balance/max_over_mean']:.3f}"
                            if "balance/max_over_mean" in record
                            else ""
                        )
                    )
            self.state.best_loss = min(self.state.best_loss, record["loss"])
        return self.metrics

    def _fit_dataset(self, dataset: PackedDataset, seq_len: int) -> PackedDataset:
        if dataset.seq_len == seq_len:
            return dataset
        try:
            return dataset.resize(seq_len)
        except ValueError:
            return dataset

    # -- evaluation ----------------------------------------------------------

    @torch.no_grad()
    def evaluate(self, batches: list[PackedBatch]) -> dict:
        self.model.eval()
        total = 0.0
        for batch in batches:
            batch = batch.to(self.device)
            out = self.model(batch.input_ids, labels=batch.labels, doc_ids=batch.doc_ids)
            total += float(out.lm_loss if out.lm_loss is not None else out.loss)
        mean = total / max(1, len(batches))
        return {"eval_loss": mean, "eval_ppl": float(torch.tensor(mean).exp())}

    # -- checkpointing -------------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "state": self.state.__dict__,
            },
            path,
        )

    def load(self, path: str | Path) -> None:
        blob = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(blob["model"])
        self.optimizer.load_state_dict(blob["optimizer"])
        self.state.__dict__.update(blob["state"])
