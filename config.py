from dataclasses import dataclass, field
import math

# ============================================================
# Hyperparameters for every module
# ============================================================
@dataclass
class InfoConfig:
    M: int = 10
    z_dim: int = 7  # Δs, e_lat_opp, e_lat_ego, v_opp, v_ego, a_ego_prev, kappa

@dataclass
class RepConfig:
    gru_hidden: int = 64
    h_dim: int = 32
    z_o_dim: int = 16


@dataclass
class InferConfig:
    n_classes: int = 3  # aggressive / conservative / neutral


@dataclass
class GenConfig:
    pass



# ============================================================
# Prediction 
# Input : belief + ego candidate
# Output : opponent 위치 (delta s 로 해야됨)
# ============================================================
@dataclass
class PredConfig:
    n_types: int = 3    # InferConfig.n_classes와 반드시 일치해야 함 (belief 차원)
    n_modes: int = 3    # 타입 하나당 MDN이 표현하는 행동 모드(mixture component) 개수
    hidden_dim: int = 64


# ============================================================
# Env
# Simulation 환경이 필요한 이유는 ?
# ============================================================
@dataclass
class TrackConfig:
    pass


# ============================================================
# Vehicle (Dynamics + Controller)
# ============================================================
@dataclass
class VehicleConfig:
    pass


# ============================================================
# Opponent Type
# discrete한 성향 (aggressive/conservative/blocker) 으로 정의한다.
# ============================================================
@dataclass
class OppConfig:
    pass


# ============================================================
# SimConfig
# 이거 필요없는데 
# ============================================================
@dataclass
class SimConfig:
    # time step
    dt: float = 0.1
    max_steps: int = 400          # 에피소드 길이 (40초)
    # 초기 위치
    ego_s0: float = 0.0
    opp_s0: float = 5.0           # ego보다 5m 앞에서 시작
    # 초기 속도
    ego_v0: float = 10.0
    opp_v0: float = 10.0
    # 충돌 조건
    collision_dist: float = 0.6   # m, |Δs|와 |Δe_lat|이 동시에 이보다 작으면 충돌
    # lookahead
    lookahead_zeta: float = 5.0   # m, kappa를 몇 m 앞에서 볼지
    # random seed
    seed: int = 0