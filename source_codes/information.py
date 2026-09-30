"""Keep the latest M interaction feature rows for Representation."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import numpy as np

from barcgp.prediction.mdn_features import history_feature_row

if TYPE_CHECKING:
    from source_codes.config import InfoConfig


class HistoryBuffer:
    def __init__(self, cfg: InfoConfig, track):
        self.cfg = cfg
        self.track = track
        self.buffer = deque(maxlen=cfg.M)

    def push(self, ego_state, opp_state, a_ego_prev: float, kappa) -> None:
        row = history_feature_row(
            ego_state, opp_state, self.track, a_ego_prev, kappa, self.cfg.z_dim
        )
        self.buffer.append(row)

    def is_ready(self) -> bool:
        return len(self.buffer) == self.cfg.M

    def get(self) -> np.ndarray:
        return np.asarray(self.buffer, dtype=np.float32)

    def reset(self) -> None:
        self.buffer.clear()
