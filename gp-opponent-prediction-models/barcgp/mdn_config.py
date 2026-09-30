from barcgp.common.pytypes import *
from barcgp.controllers.utils.controllerTypes import *
from barcgp.dynamics.models.model_types import DynamicBicycleConfig
from dataclasses import dataclass, field

MDN_HISTORY = 10
MDN_HORIZON = 12
MDN_MODES = 3
MDN_STATE_DIM = 2  # 권장: s, e_lat
MDN_HIDDEN = 64
MDN_BATCH_SIZE = 128
MDN_LR = 1e-3


# MDN 추가: GP의 dt=0.1, 트랙 폭=0.75, ego 폭=0.173 및 ego MPCC 한계를 참고.
# 후보는 트랙 안쪽의 횡목표 5개이며 속도 배율은 사용하지 않는다.
@dataclass
class GenConfig:
    lateral_offsets: list[float] = field(
        default_factory=lambda: [-0.16, -0.08, 0.0, 0.08, 0.16]
    )
    horizon: int = MDN_HORIZON
    dt: float = 0.1
    target_speed: float = 1.0
    max_lateral_accel: float = 3.0
    min_turn_radius: float = 0.6


# Generation의 후보 유효성 검사에 필요한 차량 값만 둔다.
@dataclass
class VehicleConfig:
    width: float = 0.173
    v_max: float = 1.6
    max_accel: float = 0.55
    min_accel: float = -1.0
