import time
from pathlib import Path
from datetime import datetime
from typing import Dict, Any


class CheckpointManager:
    def __init__(self, training_cfg: Dict[str, Any], policies, optimizer):
        self.policies = policies
        self.optimizer = optimizer
        self.best_metric_key = training_cfg.get("best_metric", "eval/success_rate")

        output_root = Path(training_cfg.get("output_dir", "runs"))
        run_name = training_cfg.get("run_name")
        if not run_name:
            timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            algo_name = training_cfg.get("algorithm", "ppo")
            run_name = f"{algo_name}_{timestamp}"

        self.run_dir = output_root / run_name
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.best_dir = self.run_dir / "best"
        self.log_dir = self.run_dir / "logs"

        for directory in (self.checkpoint_dir, self.best_dir, self.log_dir):
            directory.mkdir(parents=True, exist_ok=True)

        self.best_metrics = {name: float("-inf") for name in self.policies.keys()}

    def save_checkpoint(self, iteration: int, extra: Dict[str, Any] | None = None):
        metadata = {
            "iteration": iteration,
            "timestamp": time.time(),
        }
        if extra:
            metadata.update(extra)

        iter_dir = self.checkpoint_dir / f"iter_{iteration:05d}"
        iter_dir.mkdir(parents=True, exist_ok=True)

        for name in self.policies.keys():
            self._save_policy_state(
                name=name,
                directory=iter_dir,
                filename=f"{name}.pt",
                extra=metadata,
            )

    def save_best(self, iteration: int, eval_results: Dict[str, Dict[str, float]]):
        if not eval_results:
            return

        for name, metrics in eval_results.items():
            metric_value = metrics.get(self.best_metric_key)
            if metric_value is None:
                continue

            prev_best = self.best_metrics.get(name, float("-inf"))
            if metric_value > prev_best:
                self.best_metrics[name] = metric_value
                extra = {
                    "iteration": iteration,
                    "timestamp": time.time(),
                    "best_metric": metric_value,
                    "best_metric_key": self.best_metric_key,
                }
                self._save_policy_state(
                    name=name,
                    directory=self.best_dir,
                    filename=f"{name}_best.pt",
                    extra=extra,
                )

    def _save_policy_state(self, name: str, directory: Path, filename: str, extra: Dict[str, Any]):
        policy = self.policies[name]
        optimizer_state = None
        if self.optimizer is not None:
            optimizer_state = self.optimizer.get(name)
        ckpt_path = directory / filename
        policy.save(
            path=str(ckpt_path),
            optimizer=optimizer_state,
            extra=extra,
        )
