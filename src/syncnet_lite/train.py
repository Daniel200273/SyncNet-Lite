"""Training loop.

Deliberately a plain loop rather than a framework. The multitask weighting is the
thing you will spend your time tuning, and it is easier to reason about when the
optimisation step is visible on one screen.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import Config, resolve_device
from .data.dataset import SyncNetDataset, collate
from .losses import compute_loss, encoder_gradient_alignment
from .models import SyncNetLite
from .utils import count_parameters, seed_everything


@dataclass
class TrainState:
    step: int = 0
    best_val: float = float("inf")


def build_dataloaders(config: Config, device: str = "cpu") -> tuple[DataLoader, DataLoader]:
    train_set = SyncNetDataset(config.data.train_manifest, config.data)
    val_set = SyncNetDataset(config.data.val_manifest, config.data)

    # partial, not a lambda: worker processes are spawned on macOS, so the
    # collate function has to survive pickling.
    collate_fn = partial(collate, pad_id=config.text.pad_id)
    workers = config.train.num_workers

    # GRID is small enough that one epoch is ~59 batches. Without persistent
    # workers that means respawning every worker process every 59 steps, and on
    # macOS a spawned worker re-imports torch -- which costs more than the whole
    # epoch of loading it was meant to speed up. num_workers: 0 is the right
    # setting here; this keeps a raised value from silently paying that cost.
    extra = {"persistent_workers": True, "prefetch_factor": 4} if workers > 0 else {}

    def make(dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=config.train.batch_size,
            shuffle=shuffle,
            num_workers=workers,
            collate_fn=collate_fn,
            # pin_memory is a no-op on MPS and warns about it on every loader.
            pin_memory=(device == "cuda"),
            drop_last=shuffle,
            **extra,
        )

    return make(train_set, True), make(val_set, False)


def noam_schedule(step: int, warmup: int, d_model: int) -> float:
    """Inverse-sqrt schedule with linear warmup, as a multiplier on the base LR."""
    step = max(step, 1)
    return (d_model**-0.5) * min(step**-0.5, step * warmup**-1.5)


def train_step(
    model, batch, config: Config, device: str, measure_alignment: bool = False
) -> dict[str, float]:
    phonemes = batch["phonemes"].to(device)
    durations = batch["durations"].to(device)

    output = model(phonemes, durations=durations)
    breakdown = compute_loss(
        output=output,
        mel_target=batch["mel"].to(device),
        face_target=batch["face"].to(device),
        duration_target=durations,
        phoneme_padding_mask=batch["phoneme_padding_mask"].to(device),
        weights=config.loss,
        jaw_open_index=config.face.jaw_open_index,
    )

    logs = breakdown.to_log()

    # Sampled rather than every step: it costs two extra backward passes.
    if measure_alignment and output.mel is not None and output.face is not None:
        alignment = encoder_gradient_alignment(
            model.encoder.parameters(), breakdown.mel, breakdown.face
        )
        if alignment is not None:
            logs["grad_cos"] = alignment

    breakdown.total.backward()
    return logs


@torch.no_grad()
def evaluate(model, loader, config: Config, device: str) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    batches = 0

    for batch in loader:
        phonemes = batch["phonemes"].to(device)
        durations = batch["durations"].to(device)
        output = model(phonemes, durations=durations)
        breakdown = compute_loss(
            output=output,
            mel_target=batch["mel"].to(device),
            face_target=batch["face"].to(device),
            duration_target=durations,
            phoneme_padding_mask=batch["phoneme_padding_mask"].to(device),
            weights=config.loss,
            jaw_open_index=config.face.jaw_open_index,
        )
        for key, value in breakdown.to_log().items():
            totals[key] = totals.get(key, 0.0) + value
        batches += 1

    model.train()
    return {k: v / max(batches, 1) for k, v in totals.items()}


def train(config: Config, output_dir: str | Path = "runs/default") -> None:
    seed_everything(config.train.seed)
    device = resolve_device(config.train.device)
    print(f"training on {device}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = SyncNetLite(config).to(device)
    print(f"model has {count_parameters(model):,} trainable parameters")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.train.learning_rate, betas=(0.9, 0.98)
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: noam_schedule(step, config.train.warmup_steps, config.model.d_model),
    )

    train_loader, val_loader = build_dataloaders(config, device)
    state = TrainState()
    started = time.time()

    # Everything that reaches stdout also lands here. Nine runs feed one
    # comparison table, and a number that only exists in terminal scrollback is
    # a number you will re-train to recover.
    metrics_path = output_dir / "metrics.jsonl"
    metrics_file = metrics_path.open("a")
    metrics_file.write(json.dumps({"event": "start", "config": config.to_dict()}) + "\n")

    def record(payload: dict) -> None:
        metrics_file.write(json.dumps(payload) + "\n")
        metrics_file.flush()

    cosine_every = config.train.grad_cosine_every

    try:
        while state.step < config.train.max_steps:
            for batch in train_loader:
                optimizer.zero_grad(set_to_none=True)
                measure = cosine_every > 0 and (state.step + 1) % cosine_every == 0
                logs = train_step(model, batch, config, device, measure_alignment=measure)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
                optimizer.step()
                scheduler.step()
                state.step += 1

                if "grad_cos" in logs or state.step % config.train.log_every == 0:
                    record({"event": "train", "step": state.step, **logs})

                if state.step % config.train.log_every == 0:
                    elapsed = time.time() - started
                    parts = " ".join(f"{k}={v:.4f}" for k, v in logs.items())
                    print(f"step {state.step:>7} | {parts} | {elapsed / state.step:.3f}s/step")

                if state.step % config.train.checkpoint_every == 0:
                    val_logs = evaluate(model, val_loader, config, device)
                    print("  eval | " + " ".join(f"{k}={v:.4f}" for k, v in val_logs.items()))
                    record({"event": "eval", "step": state.step, **val_logs})

                    save_checkpoint(model, optimizer, state, config, output_dir / "last.pt")
                    if config.train.keep_step_checkpoints:
                        save_checkpoint(
                            model, optimizer, state, config, output_dir / f"step{state.step}.pt"
                        )
                    if val_logs["total"] < state.best_val:
                        state.best_val = val_logs["total"]
                        save_checkpoint(model, optimizer, state, config, output_dir / "best.pt")

                if state.step >= config.train.max_steps:
                    break
    finally:
        record(
            {
                "event": "end",
                "step": state.step,
                "best_val": state.best_val,
                "seconds": time.time() - started,
            }
        )
        metrics_file.close()

    print(f"\nmetrics written to {metrics_path}")


def save_checkpoint(model, optimizer, state: TrainState, config: Config, path: Path) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": state.step,
            "best_val": state.best_val,
            "config": config.to_dict(),
        },
        path,
    )


def load_checkpoint(path: str | Path, config: Config, device: str = "cpu") -> SyncNetLite:
    checkpoint = torch.load(path, map_location=device)
    model = SyncNetLite(config)
    model.load_state_dict(checkpoint["model"])
    return model.to(device)
