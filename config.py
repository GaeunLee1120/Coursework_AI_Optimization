from dataclasses import dataclass, field

@dataclass
class InfoConfig:
    M: int = 10
    z_dim: int = 7  # Δs, e_lat_opp, e_lat_ego, v_opp, v_ego, a_ego_prev, kappa

@dataclass
class RepConfig:
    gru_hidden: int = 64
    h_dim: int = 32       # 상황
    z_o_dim: int = 16     # 상대 정체성

@dataclass
class InferConfig:
    belief_dim: int = 1
    K_samples: int = 1
    beta: float = 0.05

@dataclass
class GenConfig:
    lateral_offsets: list = field(default_factory=lambda: [-1.5, -0.75, 0, 0.75, 1.5])
    speed_ratios: list = field(default_factory=lambda: [0.9, 1.0, 1.1])
    horizon: int = 18
    max_lateral_accel: float = 3.0  # m/s^2, 물리 한계