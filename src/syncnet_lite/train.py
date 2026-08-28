"""Training loop.

Deliberately a plain loop rather than a framework. The multitask weighting is the
thing you will spend your time tuning, and it is easier to reason about when the
optimisation step is visible on one screen.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .config import Config, resolve_device
from .data.dataset import SyncNetDataset, collate
from .losses import compute_loss
from .models import SyncNetLite
from .utils import count_parameters, seed_everything


@dataclass
class TrainState:
    step: int = 0
    best_val: float = float("inf")


def build_dataloaders(config: Config) -> tuple[DataLoader, DataLoader]:
    train_set = SyncNetDataset(config.data.train_manifest, config.data)
    val_set = SyncNetDataset(config.data.val_manifest, config.data)

    def make(dataset, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=config.train.batch_size,
            shuffle=shuffle,
            num_workers=config.train.num_workers,
            collate_fn=lambda b: collate(b, pad_id=config.text.pad_id),
            pin_memory=True,
            drop_last=shuffle,
        )

    return make(train_set, True), make(val_set, False)


def noam_schedule(step: int, warmup: int, d_model: int) -> float:
    """Inverse-sqrt schedule with linear warmup, as a multiplier on the base LR."""
    step = max(step, 1)
    return (d_model**-0.5) * min(step**-0.5, step * warmup**-1.5)


def train_step(model, batch, config: Config, device: str) -> dict[str, float]:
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
    breakdown.total.backward()
    return breakdown.to_log()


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

    train_loader, val_loader = build_dataloaders(config)
    state = TrainState()
    started = time.time()

    while state.step < config.train.max_steps:
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logs = train_step(model, batch, config, device)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
            optimizer.step()
            scheduler.step()
            state.step += 1

            if state.step % config.train.log_every == 0:
                elapsed = time.time() - started
                parts = " ".join(f"{k}={v:.4f}" for k, v in logs.items())
                print(f"step {state.step:>7} | {parts} | {elapsed / state.step:.3f}s/step")

            if state.step % config.train.checkpoint_every == 0:
                val_logs = evaluate(model, val_loader, config, device)
                print("  eval | " + " ".join(f"{k}={v:.4f}" for k, v in val_logs.items()))
                save_checkpoint(
                    model, optimizer, state, config, output_dir / f"step{state.step}.pt"
                )

                if val_logs["total"] < state.best_val:
                    state.best_val = val_logs["total"]
                    save_checkpoint(model, optimizer, state, config, output_dir / "best.pt")

            if state.step >= config.train.max_steps:
                break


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
