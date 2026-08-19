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
    """
    belief_dim 이 2인 이유:
      env의 숨은 성향(personality)이 연속 2차원 p = [p_aggr, p_block] 이기 때문.
      belief는 '그 2차원 생성인자에 대한 사후분포'를 담아야 하므로 차원을 맞춰준다.
      (VAE라 축이 정확히 일치하진 않지만, 표현할 수 있는 자유도는 같아야 한다.)
    """
    belief_dim: int = 2
    K: int = 5              # reparameterize()가 뽑는 belief 샘플 수 : (uncertainty를 표현하기 위해 여러 개를 뽑는다.)
    beta: float = 0.05      # KL weight
    lambda_sup: float = 0.0 # >0 이면 belief.mean 을 실제 personality에 supervised로 정렬 (train.py는 --lambda-sup 기본값 0.5로 이 항을 켜서 학습)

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
# [5] Prediction — belief + ego candidate -> opponent 반응 궤적 (multi-hypothesis)
# ============================================================
@dataclass
class PredConfig:
    """
    Reaction model = MLP + positional encoding (가장 가벼운 sequence 디코더).
      · Positional encoding : "지금이 k번째 step이다."라는 정보를 벡터로 변환해서 신경망에 알려주는 기법 (RNN없이 병렬 처리할 때, 순서 정보를 잃지 않기 위해 필요)
      · MLP : Linear와 activation function을 여러 번 쌓아서 입력 -> 숨은 층 여러개-> 출력으로 만든 가장 기본적인 신경망
      · 시간축을 RNN으로 풀지 않고, step index k를 embedding으로 넣어 T개 스텝을 '한 번에' 병렬 예측한다.
      · 파라미터/연산이 적고 학습이 빠르며, 나중에 다른 메소드(GRU/Transformer)로 교체해도 I/O 는 그대로다.
      · context encoder가 한번만 실행됨. [belief, opp_state, ego_trajectory] → MLP → ctx (128차원 벡터)
      · per-step decoder가 T번 실행됨. 

    다양성(K개 갈래)의 출처는 오직 belief 샘플링 하나뿐이다 (No Noise).
      z_k ~ N(mu, sigma)  →  서로 다른 성향 가설  →  서로 다른 반응 궤적
      EX) belief.sigma 가 작으면 K개가 겹치는 게 정상이다 (= 상대를 확신한다는 뜻).
    """
    K: int = 5              # 상대 반응 갈래 수 (multi-hypothesis)
    horizon: int = 18       # GenConfig.horizon 과 반드시 동일
    dt: float = 0.1
    opp_ctx_dim: int = 4    # (Δs, e_lat_opp, v_opp, a_opp) — env.opp_next_obs() 와 같은 스키마

    ctx_hidden: int = 128   # context encoder 출력 폭
    pos_dim: int = 16       # step index embedding 차원
    dec_hidden: int = 128   # per-step decoder 폭


# ============================================================
# [Env] 아래부터는 시뮬레이션 환경용 config
# ============================================================

@dataclass
class TrackConfig:
    """
    shape="oval"     : 직선 2개 + 반원 2개 (marl_research/env.py 의 OvalTrack 구조를 Frenet 전용으로 축약)
    shape="straight" : 곡률 없는 단순 직선 트랙. straight_track_length가 전체 길이 (wrap 안 함, 랩 개념 없음)
    """
    shape: str = "oval"           # "oval" | "straight" — env.make_track()이 이 값으로 트랙을 고른다
    width: float = 8.0            # m, 전체 폭 (±4.0m) — GenConfig.lateral_offsets(±1.5)가 들어갈 수 있어야 함
    straight_length: float = 30.0 # m, oval의 직선 구간 길이
    curve_radius: float = 12.0    # m, oval의 반원 반지름
    straight_track_length: float = 800.0  # m, shape="straight"일 때 전체 트랙 길이
    centerline_ds: float = 0.1    # m, centerline 샘플링 간격
    n_laps_visual: int = 3        # 시각화용 centerline을 몇 바퀴치 미리 만들어둘지 (oval 전용)

    @property
    def track_length(self) -> float:
        return 2 * self.straight_length + 2 * math.pi * self.curve_radius


@dataclass
class VehicleConfig:
    """ Frenet 점질량 모델  """
    max_accel: float = 4.0        # m/s^2
    max_decel: float = -6.0       # m/s^2
    max_lat_speed: float = 2.0    # m/s, 횡방향 최대 속도
    lat_tau: float = 0.35         # s, 횡방향 목표 추종 시정수 (1차 지연)
    v_min: float = 1.0            # m/s
    v_max: float = 18.0           # m/s


# ============================================================
# Opponent Type — continuous 2차원
# ============================================================
@dataclass
class OppConfig:
    """
    ★ 변경점: 성향을 discrete(aggressive/conservative/blocker)'가 아니라, 
      continuous vector p = [p_aggr, p_block] ∈ [0,1]^2 로 정의한다.

      p_aggr  (종방향 축): 0 = 보수적(멀리 벌리고 느림) … 1 = 공격적(바짝 붙고 빠름)
                          → gap_desired, v_target, accel_gain 을 동시에 움직인다.
      p_block (횡방향 축): 0 = 블로킹 안 함(중앙 유지) … 1 = ego를 완전 미러링
                          → block_gain 그 자체.

      축을 종/횡으로 분리해둔 이유: belief가 두 인자를 disentangle 하기 쉬워지고,
      "왜 이 축이 공격성인가"를 코드 한 줄로 설명할 수 있기 때문.

    이 클래스는 이제 '성향 값'이 아니라 '성향 → 정책 파라미터 변환 범위'를 담는다.
    """
    # p_aggr = 0 일 때 ↔ p_aggr = 1 일 때
    gap_desired_lo: float = 7.0    # p_aggr=0 : 7.0 m 벌린다 (conservative)
    gap_desired_hi: float = 1.5    # p_aggr=1 : 1.5 m 까지 붙는다 (aggressive)
    v_target_lo: float = 8.0    #  p_aggr=0 : 8 m/s (conservative)
    v_target_hi: float = 13.0    #  p_aggr=1 : 13 m/s (aggressive)
    accel_gain_lo: float = 0.8  # p_aggr=0 : 0.8 (conservative)
    accel_gain_hi: float = 1.6  # p_aggr=1 : 1.6 (aggressive)

    # p_block = 0 일 때 ↔ p_block = 1 일 때
    lane_pref: float = 0.0         # 선호 횡위치 — 이제 상수(0=중앙). 횡방향 성향은 p_block 이 전담한다.
    noise_std: float = 0.0         # ★ No Noise. 재현성 있는 결정론적 상대. (>0 으로 두면 예전 동작)


#* 사전 정의 성향 = 연속 공간 위의 '대표 좌표'일 뿐. 라벨링/시각화/디버깅용이고,
#  학습 데이터는 p ~ U[0,1]^2 로 연속 샘플링한다.
PERSONALITY_PRESETS = {
    "conservative": (0.05, 0.00),
    "neutral":      (0.50, 0.30),
    "aggressive":   (0.95, 0.20),
    "blocker":      (0.50, 0.90),
}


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