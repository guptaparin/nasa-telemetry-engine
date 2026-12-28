"""Train one forecaster per spacecraft on train streams only (design §5.4).

    python -m telemetry_engine.train.fit                  # SMAP, then MSL
    python -m telemetry_engine.train.fit --time-one-epoch  # projected worst case, writes nothing
"""

import argparse
import copy
import json
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch.nn import functional as F

from telemetry_engine.data.channels import Access, label_table, load_channel
from telemetry_engine.data.download import REPO_ROOT
from telemetry_engine.data.scaling import load_scalers
from telemetry_engine.train.model import TCN, n_params
from telemetry_engine.train.windows import WINDOW, columns, target_indices

SEED = 20261228
CAP = 320  # windows per channel per epoch; 512 projected 18.1 min, over the 15 min limit
BATCH = 256
LR = 1e-3
SPACECRAFT = ("SMAP", "MSL")
ARTIFACTS = REPO_ROOT / "artifacts"
TRAINING_PATH = REPO_ROOT / "results" / "training.json"

Series = list[tuple[np.ndarray, np.ndarray]]  # (input columns, values) per channel


@dataclass
class History:
    train_loss: list[float]
    val_loss: list[float]
    best_epoch: int
    windows_per_epoch: int


@dataclass(frozen=True)
class TrainReport:
    spacecraft: str
    channels: int
    n_params: int
    seed: int
    threads: int
    windows_per_channel: int
    windows_per_epoch: int
    val_windows: int
    max_epochs: int
    patience: int
    epochs_run: int
    best_epoch: int
    train_loss: list[float]
    val_loss: list[float]
    best_val_loss: float
    last_value_val_loss: float
    val_loss_channel_mean: float
    last_value_channel_mean: float
    channels_beating_last_value: int
    wall_seconds: float


class _Windows:
    """Every channel's columns side by side, so a batch is one indexing operation."""

    def __init__(self, series: Series):
        frames = np.concatenate([f for f, _ in series], axis=1)
        self.views = np.lib.stride_tricks.sliding_window_view(frames, WINDOW, axis=1)
        self.values = np.concatenate([v for _, v in series])
        lengths = np.array([f.shape[1] for f, _ in series])
        self.frame_offset = np.r_[0, np.cumsum(lengths)[:-1]]
        self.value_offset = np.r_[0, np.cumsum([len(v) for _, v in series])[:-1]]

    def index(self, channel: int, targets: np.ndarray) -> np.ndarray:
        """Rows of (window start, value position) for one channel's target frames."""
        return np.stack(
            [self.frame_offset[channel] + targets - WINDOW, self.value_offset[channel] + targets],
            axis=1,
        )

    def batch(self, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        x = np.ascontiguousarray(self.views[:, rows[:, 0]].transpose(1, 0, 2))
        return torch.from_numpy(x), torch.from_numpy(self.values[rows[:, 1]])


def _huber(model: TCN, windows: _Windows, rows: np.ndarray) -> float:
    total = 0.0
    model.eval()
    with torch.no_grad():
        for start in range(0, len(rows), 4 * BATCH):
            x, y = windows.batch(rows[start : start + 4 * BATCH])
            total += F.huber_loss(model(x)[:, 0], y, reduction="sum").item()
    return total / len(rows)


def _val_rows(windows: _Windows, series: Series) -> list[np.ndarray]:
    return [
        windows.index(i, target_indices(len(values), "val")) for i, (_, values) in enumerate(series)
    ]


def mean_val_loss(model: TCN, series: Series) -> float:
    """Huber loss over every validation window of every channel."""
    windows = _Windows(series)
    return _huber(model, windows, np.concatenate(_val_rows(windows, series)))


def last_value_loss(series: Series) -> float:
    """The same loss for 'predict the previous value'."""
    pred, true = [], []
    for _, values in series:
        targets = target_indices(len(values), "val")
        pred.append(values[targets - 1])
        true.append(values[targets])
    return F.huber_loss(
        torch.from_numpy(np.concatenate(pred)), torch.from_numpy(np.concatenate(true))
    ).item()


def train_model(
    series: Series,
    cap: int = CAP,
    max_epochs: int = 40,
    patience: int = 5,
    lr: float = LR,
    seed: int = SEED,
    log=None,
) -> tuple[TCN, History]:
    """Adam on the Huber loss, keeping the weights of the best validation epoch."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    windows = _Windows(series)
    fit_targets = [target_indices(len(values), "fit") for _, values in series]
    val_rows = np.concatenate(_val_rows(windows, series))

    model = TCN(series[0][0].shape[0] - 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = History([], [], 0, sum(min(cap, len(t)) for t in fit_targets))
    best_state = None
    for epoch in range(max_epochs):
        picked = [
            windows.index(i, rng.choice(targets, min(cap, len(targets)), replace=False))
            for i, targets in enumerate(fit_targets)
        ]
        rows = rng.permutation(np.concatenate(picked))
        model.train()
        total = 0.0
        for start in range(0, len(rows), BATCH):
            x, y = windows.batch(rows[start : start + BATCH])
            optimizer.zero_grad()
            loss = F.huber_loss(model(x)[:, 0], y, delta=1.0)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(y)
        history.train_loss.append(total / len(rows))
        history.val_loss.append(_huber(model, windows, val_rows))
        if log:
            log(f"epoch {epoch}: train {history.train_loss[-1]:.5f} val {history.val_loss[-1]:.5f}")
        if best_state is None or history.val_loss[-1] < history.val_loss[history.best_epoch]:
            history.best_epoch, best_state = epoch, copy.deepcopy(model.state_dict())
        elif epoch - history.best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, history


def channels_of(spacecraft: str) -> list[str]:
    return sorted(c for c, labels in label_table().items() if labels.spacecraft == spacecraft)


def load_series(spacecraft: str) -> Series:
    scalers = load_scalers()
    return [columns(load_channel(c, Access.TRAIN), scalers[c]) for c in channels_of(spacecraft)]


def fit(spacecraft: str, max_epochs: int = 40, patience: int = 5, cap: int = CAP) -> TrainReport:
    started = time.perf_counter()
    series = load_series(spacecraft)
    model, history = train_model(
        series, cap=cap, max_epochs=max_epochs, patience=patience,
        log=lambda line: print(f"{spacecraft} {line}", flush=True),
    )
    wall = time.perf_counter() - started

    windows = _Windows(series)
    per_channel = [
        (_huber(model, windows, rows), last_value_loss([channel]))
        for rows, channel in zip(_val_rows(windows, series), series, strict=True)
    ]
    report = TrainReport(
        spacecraft=spacecraft,
        channels=len(series),
        n_params=n_params(model),
        seed=SEED,
        threads=torch.get_num_threads(),
        windows_per_channel=cap,
        windows_per_epoch=history.windows_per_epoch,
        val_windows=sum(len(target_indices(len(v), "val")) for _, v in series),
        max_epochs=max_epochs,
        patience=patience,
        epochs_run=len(history.val_loss),
        best_epoch=history.best_epoch,
        train_loss=history.train_loss,
        val_loss=history.val_loss,
        best_val_loss=history.val_loss[history.best_epoch],
        last_value_val_loss=last_value_loss(series),
        val_loss_channel_mean=float(np.mean([m for m, _ in per_channel])),
        last_value_channel_mean=float(np.mean([b for _, b in per_channel])),
        channels_beating_last_value=sum(m < b for m, b in per_channel),
        wall_seconds=wall,
    )
    ARTIFACTS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), ARTIFACTS / f"{spacecraft.lower()}.pt")
    _record(report)
    return report


def _record(report: TrainReport) -> None:
    doc = json.loads(TRAINING_PATH.read_text("utf-8")) if TRAINING_PATH.is_file() else {}
    doc[report.spacecraft.lower()] = asdict(report)
    TRAINING_PATH.parent.mkdir(exist_ok=True)
    TRAINING_PATH.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="\n")


def time_one_epoch(cap: int = CAP, max_epochs: int = 40) -> float:
    """Seconds if both models ran every epoch. Nothing is written."""
    total = 0.0
    for spacecraft in SPACECRAFT:
        series = load_series(spacecraft)
        started = time.perf_counter()
        train_model(series, cap=cap, max_epochs=1)
        seconds = time.perf_counter() - started
        print(f"{spacecraft}: one epoch {seconds:.1f} s at cap {cap}", flush=True)
        total += seconds * max_epochs
    print(f"projected worst case for both, {max_epochs} epochs: {total / 60:.1f} min")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cap", type=int, default=CAP)
    parser.add_argument("--time-one-epoch", action="store_true")
    args = parser.parse_args()
    if args.time_one_epoch:
        time_one_epoch(args.cap)
        return
    for spacecraft in SPACECRAFT:
        report = fit(spacecraft, cap=args.cap)
        print(
            f"{spacecraft}: val {report.best_val_loss:.5f} vs last-value "
            f"{report.last_value_val_loss:.5f}, {report.epochs_run} epochs, "
            f"{report.wall_seconds:.0f} s"
        )


if __name__ == "__main__":
    main()
