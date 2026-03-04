import json
import time
from numbers import Number
from pathlib import Path
from typing import Any, Dict, Iterator, Mapping, Tuple

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # pragma: no cover - tensorboard is optional at runtime
    SummaryWriter = None


class MetricLogger:
    """Write metrics to both JSONL (for offline analysis) and TensorBoard."""

    def __init__(
        self,
        log_dir: str | Path,
        json_filename: str = "metrics.jsonl",
        enable_tensorboard: bool = True,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.log_dir / json_filename
        self.tensorboard_dir = self.log_dir / "tensorboard"
        self.writer = None

        if enable_tensorboard and SummaryWriter is not None:
            self.tensorboard_dir.mkdir(parents=True, exist_ok=True)
            self.writer = SummaryWriter(log_dir=str(self.tensorboard_dir))
        elif enable_tensorboard and SummaryWriter is None:
            print("[MetricLogger] SummaryWriter not available; TensorBoard logging disabled.")

    def log_iteration(
        self,
        iteration: int,
        rollout_stats: Dict[str, Any] | None = None,
        update_stats: Dict[str, Any] | None = None,
        eval_stats: Dict[str, Any] | None = None,
        timings: Dict[str, float] | None = None,
        extra: Dict[str, Any] | None = None,
    ) -> None:
        """Record a complete training iteration."""
        record: Dict[str, Any] = {
            "iteration": iteration,
            "timestamp": time.time(),
            "rollout": rollout_stats or {},
            "update": update_stats or {},
        }
        if eval_stats:
            record["evaluation"] = eval_stats
        if timings:
            record["timing"] = timings
        if extra:
            record["extra"] = extra

        self._append_json(record)
        self._log_tensorboard(iteration, record)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()

    def _append_json(self, record: Dict[str, Any]) -> None:
        with self.json_path.open("a", encoding="utf-8") as fp:
            json.dump(record, fp, ensure_ascii=False)
            fp.write("\n")

    def _log_tensorboard(self, step: int, record: Dict[str, Any]) -> None:
        if self.writer is None:
            return

        sections = {
            "rollout": record.get("rollout"),
            "update": record.get("update"),
            "evaluation": record.get("evaluation"),
            "timing": record.get("timing"),
            "extra": record.get("extra"),
        }

        for prefix, data in sections.items():
            if not data:
                continue
            for tag, value in self._iter_scalars(prefix, data):
                self.writer.add_scalar(tag, value, step)

    def _iter_scalars(self, prefix: str, data: Mapping[str, Any]) -> Iterator[Tuple[str, float]]:
        for key, value in data.items():
            tag = f"{prefix}/{key}" if prefix else key
            if isinstance(value, Mapping):
                yield from self._iter_scalars(tag, value)
            elif isinstance(value, Number):
                yield tag, float(value)
