"""Photometric-only SH0 refinement and stopping for free-camera pyramid BA."""
from collections import deque

import numpy as np


class PhotometricSchedule:
    def __init__(self, initial, *, block=4, tolerance=.002, consecutive=2,
                 patience=4, average_window=32, fixed_tail=False):
        if (initial < 0 or block < 2 or not 0 < tolerance < 1 or consecutive < 1
                or patience < consecutive or average_window < 1):
            raise ValueError("Invalid photometric schedule")
        self.level = initial
        self.block = block
        self.tolerance = tolerance
        self.consecutive = consecutive
        self.patience = patience
        self.tail = deque(maxlen=average_window)
        if fixed_tail and average_window % block:
            raise ValueError("The fixed tail must contain whole audit blocks")
        self.fixed_tail = fixed_tail
        self.dense = False
        self.done = False
        self.reset_stage()

    def reset_stage(self):
        self.stable = self.stale = self.rejected = 0
        self.best = np.inf
        self.scores = []
        self.accepted = 0

    def update(self, db, accepted, state):
        """Accumulate *unaveraged* validation scores independently at each resolution."""
        if self.done or not np.isfinite(db):
            raise ValueError("Invalid photometric update")
        if self.dense:
            self.tail.append(state)
        self.scores.append(db)
        self.accepted += accepted
        if len(self.scores) < self.block:
            return {}
        slope = np.polyfit(np.arange(self.block), self.scores, 1)[0]
        rate = float(10 ** (-slope / 10) - 1)
        mse = float(np.mean(10 ** (-np.asarray(self.scores) / 10)))
        self.rejected = self.rejected + 1 if not self.accepted else 0
        if self.rejected >= self.consecutive:
            raise RuntimeError("No accepted camera step in consecutive audit windows")
        self.stable = self.stable + 1 if self.accepted and abs(rate) < self.tolerance else 0
        if mse < self.best * (1 - self.tolerance):
            self.best, self.stale = mse, 0
        else:
            self.stale += 1
        self.scores.clear()
        self.accepted = 0
        info = dict(audit_mse_rate=rate, block_mse=mse, stable_blocks=self.stable,
                    stale_blocks=self.stale, transition="stay", next_level=self.level)
        if self.dense and len(self.tail) < self.tail.maxlen:
            return info
        if self.dense and self.fixed_tail:
            self.done = True
            info.update(transition="stop", reason="fixed_tail")
            return info
        if self.stable < self.consecutive and self.stale < self.patience:
            return info
        info["reason"] = "stable" if self.stable >= self.consecutive else "plateau"
        if self.level:
            self.level -= 1
            info.update(transition="refine", next_level=self.level)
        elif not self.dense:
            self.dense = True
            info.update(transition="densify")
        else:
            self.done = True
            info.update(transition="stop")
        self.reset_stage()
        return info

    def mean_state(self, density):
        from src.directional_density import RefinementMean
        if not self.done or len(self.tail) != self.tail.maxlen:
            raise ValueError("Cannot average an unfinished photometric run")
        mean = RefinementMean(self.tail[0], density)
        for state in self.tail:
            mean.accumulate(state, density)
        return mean.result()[0]
