"""Log dense three-gate GDN-2 health metrics (gate diversity and recurrent state norm) on logged steps."""

from __future__ import annotations

import logging
import math

from transformers import TrainerCallback

from halo.models.families.qwen3_5_gdn2 import Qwen3_5GDN2Mixer

logger = logging.getLogger(__name__)


def _evenly_spaced(items: list[Qwen3_5GDN2Mixer], limit: int) -> list[Qwen3_5GDN2Mixer]:
    if len(items) <= limit:
        return items
    step = (len(items) - 1) / max(limit - 1, 1)
    indices = sorted({round(i * step) for i in range(limit)})
    return [items[i] for i in indices]


class GDN2MetricsCallback(TrainerCallback):
    """Logs ``gdn2/*`` diagnostics on logging steps only and raises on any non-finite gate or state metric."""

    def __init__(self, log_every_n_steps: int = 1, max_sampled_layers: int = 4):
        if log_every_n_steps < 1:
            raise ValueError(f"GDN2MetricsCallback: log_every_n_steps must be >= 1, got {log_every_n_steps}.")
        if max_sampled_layers < 1:
            raise ValueError(f"GDN2MetricsCallback: max_sampled_layers must be >= 1, got {max_sampled_layers}.")
        self.log_every_n_steps = int(log_every_n_steps)
        self.max_sampled_layers = int(max_sampled_layers)
        self._mixers: list[Qwen3_5GDN2Mixer] = []
        self._pending: dict[str, float] = {}

    def _discover_mixers(self, model) -> None:
        if model is None:
            return
        found = [
            mod
            for name, mod in model.named_modules()
            if isinstance(mod, Qwen3_5GDN2Mixer) and ".original_module" not in name
        ]
        self._mixers = _evenly_spaced(found, self.max_sampled_layers)

    def _will_log_step(self, args, state) -> bool:
        next_step = int(getattr(state, "global_step", 0)) + 1
        if next_step == 1 and bool(getattr(args, "logging_first_step", False)):
            return True
        return next_step % self.log_every_n_steps == 0

    def _set_recording(self, enabled: bool) -> None:
        for mixer in self._mixers:
            mixer._record_gdn2_stats = enabled
            mixer._last_gdn2_stats = None

    def on_train_begin(self, args, state, control, **kwargs):
        self._discover_mixers(kwargs.get("model"))
        self._pending = {}
        self._set_recording(False)

    def on_step_begin(self, args, state, control, **kwargs):
        if not self._mixers:
            self._discover_mixers(kwargs.get("model"))
        if not self._mixers:
            return
        self._set_recording(self._will_log_step(args, state))

    def on_step_end(self, args, state, control, **kwargs):
        if not self._mixers:
            self._discover_mixers(kwargs.get("model"))
        recorded = [mixer._last_gdn2_stats for mixer in self._mixers if mixer._last_gdn2_stats is not None]
        self._set_recording(False)
        if not recorded:
            return
        for layer_idx, stats in enumerate(recorded):
            bad = {k: v for k, v in stats.items() if not math.isfinite(float(v))}
            if bad:
                step = getattr(state, "global_step", 0)
                raise FloatingPointError(
                    f"GDN2MetricsCallback detected non-finite GDN-2 metric at step {step} (sample {layer_idx}): {bad}"
                )
        n = len(recorded)
        self._pending = {
            "gdn2/var_b": sum(float(s["var_b"]) for s in recorded) / n,
            "gdn2/b_w_l2": sum(float(s["b_w_l2"]) for s in recorded) / n,
            "gdn2/mean_decay": sum(float(s["mean_decay"]) for s in recorded) / n,
            "gdn2/max_state_norm": max(float(s["max_state_norm"]) for s in recorded),
        }

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is not None and self._pending:
            logs.update(self._pending)
            self._pending = {}

    def on_train_end(self, args, state, control, **kwargs):
        self._set_recording(False)
