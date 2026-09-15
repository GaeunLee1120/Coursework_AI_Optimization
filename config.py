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
    lateral_offsets: list = field(default_factory=lambda: [-0.5, -0.25, 0, 0.25, 0.5])  # ego 횡방향 목표 위치 (m)
    speed_ratios: list = field(default_factory=lambda: [0.9, 1.0, 1.1])  # ego 종방향 목표 속도 배율
    horizon: int = 18   # dt=0.1s 기준 1.8s. Prediction의 T와 반드시 동일해야 함
    dt: float = 0.1
    max_lateral_accel: float = 3.0  # m/s^2, 물리 한계
    min_turn_radius: float = 0.78   # m, VehicleConfig().min_turn_radius와 일치 (bicycle model 최소회전반경)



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
# Opponent Type
# discrete한 성향 (aggressive/conservative/neutral) — InferConfig.n_classes와 개수/순서 일치
# ============================================================
@dataclass
class OppConfig:
    types: tuple = ("aggressive", "conservative", "neutral")
    # 타입별 (gap_desired[m], v_target[m/s], accel_gain, block_gain[0~1]) — 인덱스가 타입 순서와 일치
    gap_desired: tuple = (0.5, 2.0, 1.2)
    v_target: tuple = (6.0, 2.5, 4.0)
    accel_gain: tuple = (1.6, 0.8, 1.2)
    block_gain: tuple = (0.7, 0.0, 0.2)
    lane_pref: float = 0.0       # 선호 횡위치 (0=중앙)
    noise_std: float = 0.0       # >0이면 scripted 행동에 재현 불가능한 노이즈 추가 (기본은 결정론적)

# ============================================================
# Env
# Simulation 환경 — 모듈 파이프라인을 굴려서 데이터를 쌓기 위한 최소 시뮬레이터
# ============================================================
@dataclass
class TrackConfig:
    """ F1TENTH 1/10 scale 실내 트랙 기준 (차량 폭 ~0.3m, 트랙 폭 1.5~2m급) """

# ============================================================
# Vehicle (Dynamics + Controller) — Frenet kinematic bicycle model
# F1TENTH 1/10 scale 실제 스펙 기준 (wheelbase, max_steer)
# ============================================================
@dataclass
class VehicleConfig:





# ============================================================
# SimConfig
# 이거 필요없는데 
# ============================================================
@dataclass
class SimConfig: