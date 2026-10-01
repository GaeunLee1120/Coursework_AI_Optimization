from barcgp.common.pytypes import *
from barcgp.controllers.utils.controllerTypes import *
from barcgp.dynamics.models.model_types import DynamicBicycleConfig
from dataclasses import dataclass, field
from typing import List


# Shared data and generation settings
MDN_HISTORY = 10
MDN_HORIZON = 12
# MDN_MODES = 3
# MDN_STATE_DIM = 2  # (s, e_lat) : 기존 연구에서 썼던 4개 물리량 대신 일단 2개로 시작
# MDN_HIDDEN = 64
# MDN_BATCH_SIZE = 128
# MDN_LR = 1e-3


# MDN 추가: GP의 dt=0.1, 트랙 폭=0.75, ego 폭=0.173 및 ego MPCC 한계를 참고.
# 후보는 트랙 안쪽의 횡목표 5개이며 속도 배율은 사용하지 않음.
@dataclass
class GenConfig:
    lateral_offsets: List[float] = field(
        default_factory=lambda: [-0.16, -0.08, 0.0, 0.08, 0.16]
    )
    horizon: int = MDN_HORIZON  # generation horizon은 prediction horizon과 동일하게
    dt: float = 0.1
    target_speed: float = 1.0
    max_lateral_accel: float = 3.0
    min_turn_radius: float = 0.6


# Generation의 후보 유효성 검사에 필요함. (Feasible 체크, 제한)
@dataclass
class VehicleConfig:
    width: float = 0.173
    v_max: float = 1.6
    max_accel: float = 0.55
    min_accel: float = -1.0
