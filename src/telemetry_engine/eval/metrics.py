"""The metrics of design §4.4. No point adjustment, except the labeled legacy footnote.

Counts are pooled over channels (events, ranges, nominal frames); PR-AUC and prevalence are
means over channels.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from telemetry_engine.types import Interval

GAP = 10  # alarm runs this close together are one alarm event
RESAMPLES = 1000
SEED = 20261228


@dataclass(frozen=True)
class ChannelScore:
    tp: int  # true events that some alarm event overlaps
    fn: int
    fp: int  # alarm events that overlap no true event
    event_delays: list[int | None]  # per true event; None if it was missed
    nominal: int  # frames outside every true event
    alarm_nominal: int
    ap: float  # NaN without a positive frame
    prevalence: float
    range_recall_sum: float
    n_true: int
    range_precision_sum: float
    n_pred: int
    pa_tp: int
    pa_fp: int
    pa_fn: int

    @property
    def delays(self) -> list[int]:
        return [d for d in self.event_delays if d is not None]

    @property
    def fa_per_1000(self) -> float:
        return 1000 * self.fp / self.nominal if self.nominal else 0.0

    @property
    def duty(self) -> float:
        return self.alarm_nominal / self.nominal if self.nominal else 0.0


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and last frame of every run of True."""
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return edges[::2], edges[1::2] - 1


def to_events(alarm: np.ndarray, gap: int = GAP) -> list[Interval]:
    """Alarm runs, merged when `gap` or fewer quiet frames separate them."""
    starts, ends = _runs(np.asarray(alarm, dtype=bool))
    if not len(starts):
        return []
    split = starts[1:] - ends[:-1] - 1 > gap
    firsts, lasts = starts[np.r_[True, split]], ends[np.r_[split, True]]
    return [Interval(int(a), int(b)) for a, b in zip(firsts, lasts, strict=True)]


def _range_scores(ranges: list[Interval], others: list[Interval]) -> list[float]:
    """Tatbul et al. 2018 with alpha = 0, flat bias and reciprocal cardinality, per range."""
    out = []
    for r in ranges:
        hits = [min(r.end, o.end) - max(r.start, o.start) + 1 for o in others if r.overlaps(o)]
        out.append(sum(hits) / r.length / len(hits) if hits else 0.0)
    return out


def _mean(total: float, n: int) -> float:
    return total / n if n else 0.0


def _f1(precision: float, recall: float) -> float:
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def range_precision(pred: list[Interval], truth: list[Interval]) -> float:
    return _mean(sum(_range_scores(pred, truth)), len(pred))


def range_recall(pred: list[Interval], truth: list[Interval]) -> float:
    return _mean(sum(_range_scores(truth, pred)), len(truth))


def range_f1(pred: list[Interval], truth: list[Interval]) -> float:
    return _f1(range_precision(pred, truth), range_recall(pred, truth))


def average_precision(score: np.ndarray, y: np.ndarray) -> float:
    """Area under the precision-recall steps; equal scores move in one step."""
    score, y = np.asarray(score), np.asarray(y, dtype=bool)
    positives = int(y.sum())
    if not positives:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    ranked, hits = score[order], np.cumsum(y[order])
    last = np.r_[ranked[1:] != ranked[:-1], True]  # the last frame of each tied group
    hits, seen = hits[last], np.flatnonzero(last) + 1
    return float(np.sum(np.diff(np.r_[0, hits]) * hits / seen) / positives)


def score_channel(alarm: np.ndarray, fused: np.ndarray, truth: list[Interval]) -> ChannelScore:
    alarm = np.asarray(alarm, dtype=bool)
    y = np.zeros(len(alarm), dtype=bool)
    for event in truth:
        y[event.start : event.end + 1] = True
    events = to_events(alarm)

    delays: list[int | None] = []
    adjusted = alarm.copy()
    for event in truth:
        inside = np.flatnonzero(alarm[event.start : event.end + 1])
        found = any(event.overlaps(e) for e in events)
        delays.append(int(inside[0]) if len(inside) else (0 if found else None))
        if len(inside):
            adjusted[event.start : event.end + 1] = True

    tp = sum(d is not None for d in delays)
    return ChannelScore(
        tp=tp,
        fn=len(truth) - tp,
        fp=sum(not any(e.overlaps(t) for t in truth) for e in events),
        event_delays=delays,
        nominal=int((~y).sum()),
        alarm_nominal=int((alarm & ~y).sum()),
        ap=average_precision(fused, y),
        prevalence=float(y.mean()),
        range_recall_sum=sum(_range_scores(truth, events)),
        n_true=len(truth),
        range_precision_sum=sum(_range_scores(events, truth)),
        n_pred=len(events),
        pa_tp=int((adjusted & y).sum()),
        pa_fp=int((adjusted & ~y).sum()),
        pa_fn=int((~adjusted & y).sum()),
    )


def aggregate(scores: Sequence[ChannelScore]) -> dict:
    tp, fn, fp = (sum(getattr(s, k) for s in scores) for k in ("tp", "fn", "fp"))
    nominal = sum(s.nominal for s in scores)
    delays = [d for s in scores for d in s.delays]
    aps = [s.ap for s in scores if not np.isnan(s.ap)]
    recall, precision = _mean(tp, tp + fn), _mean(tp, tp + fp)
    r_recall = _mean(sum(s.range_recall_sum for s in scores), sum(s.n_true for s in scores))
    r_precision = _mean(sum(s.range_precision_sum for s in scores), sum(s.n_pred for s in scores))
    return {
        "channels": len(scores),
        "events": tp + fn,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "event_recall": recall,
        "event_precision": precision,
        "event_f1": _f1(precision, recall),
        "range_recall": r_recall,
        "range_precision": r_precision,
        "range_f1": _f1(r_precision, r_recall),
        "pr_auc": float(np.mean(aps)) if aps else None,
        "prevalence": float(np.mean([s.prevalence for s in scores])) if scores else None,
        "delay_median": float(np.median(delays)) if delays else None,
        "delay_p90": float(np.percentile(delays, 90)) if delays else None,
        "nominal_frames": nominal,
        "fa_per_1000": _mean(1000 * fp, nominal),
        "duty": _mean(sum(s.alarm_nominal for s in scores), nominal),
    }


def pa_f1_legacy(scores: Sequence[ChannelScore]) -> float:
    """Legacy, inflated; do not compare: one alarm frame credits its whole event."""
    tp, fp, fn = (sum(getattr(s, k) for s in scores) for k in ("pa_tp", "pa_fp", "pa_fn"))
    return _mean(2 * tp, 2 * tp + fp + fn)


def bootstrap_ci(
    scores: Sequence,
    fn: Callable[[list], float | None],
    n: int = RESAMPLES,
    seed: int = SEED,
) -> tuple[float, float] | None:
    """95% interval of fn over channels resampled with replacement."""
    rng = np.random.default_rng(seed)
    values = []
    for picked in rng.integers(0, len(scores), (n, len(scores))):
        value = fn([scores[i] for i in picked])
        if value is not None:
            values.append(value)
    if not values:
        return None
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
