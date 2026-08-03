from dataclasses import dataclass, field
import math

@dataclass
class InfoConfig:
    M: int = 10
    z_dim: int = 7  # Δs, e_lat_opp, e_lat_ego, v_opp, v_ego, a_ego_prev, kappa

@dataclass
class RepConfig:
    gru_hidden: int = 64    # GRU가 각 타임스텝마다 유지·갱신하는 내부 상태 벡터
    h_dim: int = 32       # 상황
    z_o_dim: int = 16     # 상대 정체성

@dataclass
class InferConfig:
    belief_dim: int = 1 
    K_samples: int = 1
    beta: float = 0.05

@dataclass
class GenConfig:
    lateral_offsets: list = field(default_factory=lambda: [-1.5, -0.75, 0, 0.75, 1.5])  # ego의 횡방향 목표 위치 (m) 
    " 중앙선에서 왼쪽 1.5m, 왼쪽 0.75m, 중앙선, 오른쪽 0.75m, 오른쪽 1.5m "
    speed_ratios: list = field(default_factory=lambda: [0.9, 1.0, 1.1]) # ego의 종방향 목표 속도 배율
    " 0.9= 10% 감속, 1.1= 10% 가속, 1.0= 유지 "
    horizon: int = 18   # dt = 0.1s, horizon (18 steps) = 1.8s
    dt: float = 0.1     # 스텝 간격 (s) — quintic을 '초' 단위로 풀기 위해 필요
    max_lateral_accel: float = 3.0  # m/s^2, 물리 한계


# ============================================================
# [Env] 아래부터는 시뮬레이션 환경용 config
# ============================================================

@dataclass
class TrackConfig:
    """ Oval track: 직선 2개 + 반원 2개 (marl_research/env.py 의 OvalTrack 구조를 Frenet 전용으로 축약) """
    width: float = 4.0            # m, 전체 폭 (±2.0m) — GenConfig.lateral_offsets(±1.5)가 들어갈 수 있어야 함
    straight_length: float = 30.0 # m, 직선 구간 길이
    curve_radius: float = 12.0    # m, 반원 반지름
    centerline_ds: float = 0.1    # m, centerline 샘플링 간격
    n_laps_visual: int = 3        # 시각화용 centerline을 몇 바퀴치 미리 만들어둘지

    @property
    def track_length(self) -> float:
        return 2 * self.straight_length + 2 * math.pi * self.curve_radius


@dataclass
class VehicleConfig:
    """ Frenet 점질량 모델 (research_2는 Frenet 공간에서만 계획/시각화하므로 Cartesian 동역학 불필요) """
    max_accel: float = 4.0        # m/s^2
    max_decel: float = -6.0       # m/s^2
    max_lat_speed: float = 2.0    # m/s, 횡방향 최대 속도
    lat_tau: float = 0.35         # s, 횡방향 목표 추종 시정수 (1차 지연)
    v_min: float = 1.0            # m/s
    v_max: float = 18.0           # m/s


@dataclass
class OppConfig:
    """
    상대 성향(personality) 정의 — Inference가 추론해야 할 '정답 타입'의 원천.
    marl_research/config.py 의 PersonalityConfig(aggressive/conservative/blocker)를
    reward 계수가 아니라 '직접 행동을 만드는 scripted policy 파라미터'로 옮겨온 것.
    """
    name: str = "neutral"
    v_target: float = 10.0        # m/s, 목표 속도
    gap_desired: float = 4.0      # m, ego와 유지하려는 종방향 간격 (작을수록 공격적)
    lane_pref: float = 0.0        # m, 선호 횡위치 (0=중앙)
    block_gain: float = 0.0       # ego의 e_lat을 얼마나 따라가며 막는지 (0=무시, 1=완전 미러링)
    accel_gain: float = 1.0       # 속도 오차 → 가속 P게인
    noise_std: float = 0.15       # 행동 노이즈 (같은 타입이라도 궤적이 매번 달라지도록)


#* 3가지 사전 정의 성향 — Inference의 belief가 구분해내야 할 대상
PERSONALITIES = {
    "aggressive":   OppConfig(name="aggressive",   v_target=13.0, gap_desired=1.5,
                              lane_pref=-1.0, block_gain=0.2, accel_gain=1.6, noise_std=0.25),
    "conservative": OppConfig(name="conservative", v_target=8.0,  gap_desired=7.0,
                              lane_pref=0.0,  block_gain=0.0, accel_gain=0.8, noise_std=0.10),
    "blocker":      OppConfig(name="blocker",      v_target=10.5, gap_desired=3.0,
                              lane_pref=0.0,  block_gain=0.9, accel_gain=1.2, noise_std=0.15),
}


@dataclass
class SimConfig:
    dt: float = 0.1
    max_steps: int = 400          # 에피소드 길이 (40초)
    ego_s0: float = 0.0
    opp_s0: float = 5.0           # ego보다 5m 앞에서 시작
    ego_v0: float = 10.0
    opp_v0: float = 10.0
    collision_dist: float = 0.6   # m, |Δs|와 |Δe_lat|이 동시에 이보다 작으면 충돌
    lookahead_zeta: float = 5.0   # m, kappa를 몇 m 앞에서 볼지
    seed: int = 0