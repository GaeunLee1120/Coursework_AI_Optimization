"""
config.py -- 전체 파이프라인의 하이퍼파라미터 한 곳 모음

스케일 기준: F1TENTH 1/10 scale, 실내 트랙
  차량 0.50 x 0.20 m, wheelbase 0.33 m, 실주행 속도 2~4 m/s
  트랙 폭 1.5 m, 랩 길이 ~30 m

모듈 순서:
  E1 정보(H_t 버퍼) -> E2 표현(encoder) -> E4 생성(ego 후보) -> E5 예측(MDN)
  -> E8 결정(RL) -> E10 행동(MPCC)
  E3 단계는 없다 (구 Inference 삭제). z_O supervision용 AuxThetaHead는
  예측 경로 밖의 보조 head이며 E2_representation.py 안에 함께 있다.
"""
from dataclasses import dataclass, field
import math


# ============================================================
# E1. 정보 -- scene history buffer
# ============================================================
@dataclass
class InfoConfig:
    M: int = 10        # history 길이 [스텝]. 1.0초 분량 (dt=0.1)
    z_dim: int = 9     # H_t 한 행의 차원
    #   [Δs, e_lat_opp, e_lat_ego, v_opp, v_ego, a_ego_prev, kappa0, kappa1, kappa2]
    #   kappa 3개 = 전방 lookahead 곡률. pytypes.TrackLookahead의 기본값이
    #   l=1.5m, dl=0.5m -> n=3 이라 track.update_curvature()가 공짜로 채워준다.
    #   (전방 0.0 / 0.5 / 1.0 m 지점의 곡률)


# ============================================================
# E2. 표현 (= Encoder)
# 아키텍처(gru/tcn)와 잠재변수 형식(deterministic)은 독립된 선택.
#   - 아키텍처  : encoder 필드로 교체 (ablation용으로 둘 다 보존)
#   - 잠재변수  : deterministic (z_O가 곧 벡터 그 자체).
#                 stochastic(VIB)으로 가려면 head 폭 2배 + 샘플링 1줄 + KL 1항.
# z_O의 "의미"를 만드는 것은 아키텍처가 아니라 목적함수(aux MSE + MDN NLL)다.
# ============================================================
@dataclass
class RepConfig:
    encoder: str = "gru"                # "gru"(채택) | "tcn"(ablation 비교군)

    # --- GRU backbone (채택) ---
    gru_hidden: int = 64

    # --- TCN(causal dilated conv) backbone : ablation 비교군으로만 보존 ---
    # receptive field = 1 + (kernel-1)*sum(dilations) = 1 + 2*(1+2+4) = 15 > M=10
    # 이 값이 "상대를 식별하는 데 몇 스텝을 봐야 하는가"이고, 명시적이라 ablation 가능
    tcn_channels: int = 64
    tcn_kernel: int = 3
    tcn_dilations: tuple = (1, 2, 4)

    # H_t의 마지막 행(=현재 EV/OV 상태)을 head 직전에 skip으로 concat
    use_current_skip: bool = True

    # --- 2-head 출력 ---
    h_dim: int = 32      # h_t : 주행 맥락 (곡률/앞뒤/속도차) -> E5 + E8
    z_o_dim: int = 8     # z_O : 상대 정책 (θ의 추정치)       -> E5 (+ AuxThetaHead)
    # θ의 자유도가 4이므로 8은 여유 있으면서 과하지 않은 크기. ablation 대상.


# ============================================================
# 보조 theta head  --> 구현은 E2_representation.py 안에 있다 (AuxThetaHead)
#
# 별도 단계(구 E3)가 아니라 "encoder를 학습시키는 장치"이므로 E2에 합쳤다.
# 예측 경로(forward)에 없고 학습 경로(backward)에만 있어서, 추론 시점에
# 삭제해도 예측 파이프라인은 그대로 동작한다.
#
# !! 구 Inference 모듈(z_O -> belief 3-class softmax)은 삭제되었다.
#    belief를 쓰지 않기로 했으므로(E5가 자체 softmax head로 mixture weight를
#    만든다) 존재 이유가 없다. E3-1_validation_CE_loss.py도 함께 삭제
#    (theta가 연속이 되어 CE 자체가 성립하지 않는다).
#    -> 파이프라인에 E3 단계는 더 이상 없다.
# ============================================================
@dataclass
class AuxConfig:
    theta_dim: int = 4          # OppConfig의 θ 축 개수와 반드시 일치
    loss: str = "mse"           # θ_norm(4)에 대한 회귀


# ============================================================
# E4. 생성 -- ego 후보 궤적 (quintic lattice)
# ============================================================
@dataclass
class GenConfig:
    # 후보 5개 = lateral 5 x speed 1.
    # 종방향 자유도를 접은 이유: 핵심 상호작용이 "상대가 lateral distance를 줄여
    # 진로를 막는다"는 횡방향 서사이므로 횡방향 자유도를 남긴다.
    lateral_offsets: list = field(default_factory=lambda: [-0.4, -0.2, 0.0, 0.2, 0.4])
    speed_ratios: list = field(default_factory=lambda: [1.0])

    horizon: int = 18            # T [스텝]. 1.8초. E5가 쓰는 T와 반드시 동일
    dt: float = 0.1
    max_lateral_accel: float = 3.0   # [m/s^2] feasibility 컷
    min_turn_radius: float = 0.78    # [m] VehicleConfig.min_turn_radius와 일치

    @property
    def n_candidates(self) -> int:
        """feasibility 필터 전 최대 후보 수 = E8의 action space 크기 (고정)."""
        return len(self.lateral_offsets) * len(self.speed_ratios)


# ============================================================
# E5. 예측 (MDN, one-shot multi-step)
# Input  : z_O + h_t + ego 후보 궤적 1개
# Output : K갈래 가설 -- mean (K,T,2), sigma (K,T,2), weight (K,)
#
# one-shot = T스텝 전체를 forward 1회로 (스텝 수가 1이라는 뜻이 아님).
#   autoregressive 대신 택한 이유: (1) 후보 5개 x 1 forward면 RL 학습이 가능,
#   (2) 매 스텝 샘플링하면 T스텝 후 모드가 K^T로 흩어져 "K갈래"가 무의미해짐,
#   (3) decision이 쓰는 multi-step 목적함수를 직접 최적화 (exposure bias 없음).
#
# !! K=3은 예전 n_types=3과 숫자만 같고 의미가 다르다.
#    예전 3 = 정체 타입(aggressive/neutral/conservative)
#    지금 3 = 행동 모드(같은 상대라도 왼쪽으로 막을지 오른쪽으로 막을지 등)
#    θ가 연속이 된 지금 "타입"은 존재하지 않는다.
# ============================================================
@dataclass
class PredConfig:
    n_modes: int = 3             # K -- mixture component(행동 모드) 개수
    hidden_dim: int = 64
    log_sigma_min: float = -10.0  # sigma = exp(clamp(log_sigma)) 수치 안정화
    log_sigma_max: float = 2.0


# ============================================================
# 상대 정책 파라미터 theta
# theta = (gap_desired, v_target, accel_gain, block_gain) -- 4차원 연속 벡터
# 에피소드마다 1회 균등 샘플링, 에피소드 내 불변.
#
# !! z_O가 의미를 가지려면 H(theta) > 0 이어야 한다. 이 범위가 곧 p(theta)의 정의다.
# !! "aggressive/neutral/conservative"는 theta가 아니라 theta 공간 안의 영역에
#    붙인 이름이다. 학습에는 쓰지 않고 시각화/해석용 coarse label로만 파생시킨다.
# ============================================================
@dataclass
class OppConfig:
    # (min, max) 균등 샘플링 범위
    gap_desired: tuple = (0.5, 2.0)    # [m]    유지하려는 종방향 간격
    v_target: tuple = (2.0, 4.0)       # [m/s]  목표 속도 (F1TENTH 실주행 범위)
    accel_gain: tuple = (0.8, 1.6)     # [-]    속도 오차에 대한 가속 반응 세기
    block_gain: tuple = (0.0, 0.7)     # [0~1]  ego의 e_lat을 따라가는 정도
    #   block_gain이 "공격성"의 정의 그 자체:
    #     e_lat_target = (1-block_gain)*lane_pref + block_gain*ego.e_lat
    #   -> "actively obstructs the EV by minimizing the lateral distance"

    lane_pref: float = 0.0             # 선호 횡위치 (0 = 중앙선)
    noise_std: float = 0.0             # >0이면 scripted 행동에 노이즈 (기본 결정론적)

    # --- 제어 게인 (theta가 아님. 모든 상대가 공유하는 정책 구조의 상수) ---
    # 종방향: gap_desired를 setpoint로 하는 대칭 P제어
    #   원래는 gap < gap_desired일 때만 가속했다(하한으로만 작동).
    #   그러면 초기 속도차가 30초간 누적되어(0.3 m/s x 30s = 9m) 두 차가 벌어지고
    #   block_gain이 행동으로 드러나지 않아 z_O가 배울 신호가 사라진다.
    #   실측: 최근접 |Δs| 중앙값 4.7m -> 대칭 P제어로 교정.
    gap_gain: float = 2.5              # a_gap = -gap_gain * (gap - gap_desired)
    overtaken_gain: float = 0.8        # gap <= 0 (추월당함) 일 때의 복귀 가속 게인
    gap_accel_limit: float = 3.0       # [m/s^2] a_gap 항의 절대 상한

    # 횡방향: e_target의 1차 저역통과 + 안전 마진
    #   e_target이 ego.p.x_tran을 직접 따라가면 ego가 후보를 바꿀 때 목표가 튀어
    #   pure pursuit이 오버슈트한다. 실측: 상대 |e_lat| 최대 중앙값 0.757 >
    #   half_width 0.75 -> off_track 원인의 11/12가 상대였다.
    e_target_smooth: float = 0.25      # 0=고정, 1=즉시 추종. 목표 변화율 제한
    e_target_margin: float = 0.10      # [m] half_width - 차폭/2 에서 추가로 뺄 마진

    # 시각화/해석용 coarse label (학습에 쓰지 않음). block_gain 범위를 3등분.
    coarse_names: tuple = ("conservative", "neutral", "aggressive")
    coarse_edges: tuple = (0.2333, 0.4667)   # 0~0.7의 3등분 경계

    @property
    def theta_names(self) -> tuple:
        return ("gap_desired", "v_target", "accel_gain", "block_gain")

    @property
    def theta_bounds(self) -> tuple:
        """(min,max) 4개. θ_norm 정규화/역정규화에 사용."""
        return (self.gap_desired, self.v_target, self.accel_gain, self.block_gain)


# ============================================================
# 트랙
# gp-repo track_lib 기하를 F1TENTH 스케일로 확대 (평균 3 m/s x 30s = 90m ~ 3랩)
# 검증: curve_enter 12 + curve ~5 + curve_exit 15 = 32.0 m
# ============================================================
@dataclass
class TrackConfig:
    width: float = 1.5      # [m] F1TENTH 실내 규격.
                            #     half_width 0.75 > max|e_lat| 0.4 + 차폭/2 0.1 = 0.5
                            #     -> 여유 0.25m. 추종 오차로 인한 off_track을 막는 마진
    slack: float = 0.8      # 트랙 이탈 판정 여유 [m]

    # 에피소드마다 랜덤 선택되는 트랙 종류 (학습용)
    types: tuple = ("straight", "curve", "corner_only", "chicane")

    straight_length: float = 30.0       # [m]

    # curve : 진입직선 + 커브 + 탈출직선
    curve_enter: float = 12.0
    curve_exit: float = 15.0
    curve_swept_angle: tuple = (math.pi / 5, math.pi / 1.2)   # [rad] 샘플링 범위
    # curve_length는 s_min = 0.5*width*|alpha|*1.05 를 하한으로 [s_min, 2*s_min] 샘플링.
    # 이 가드가 최대 선회각에서도 커브 반경 >= width/2 = 0.75m 를 보장하고,
    # min_turn_radius 0.78m 경계에 딱 걸린다 (gp-repo의 공식을 폭만 바꿔 재사용).

    # corner_only : 진입/탈출 직선을 짧게 -> 코너 구간 비중이 큰 트랙
    corner_enter: float = 3.0
    corner_exit: float = 3.0

    # chicane : S자 2연속
    chicane_enter: float = 12.0
    chicane_curve1: float = 4.0
    chicane_mid: float = 1.5
    chicane_curve2: float = 4.0
    chicane_exit: float = 15.0
    chicane_swept_angle: tuple = (math.pi / 7, math.pi / 3)

    # 학습에 쓰지 않고 평가만 하는 트랙 (held-out 트랙 일반화 실험)
    eval_only_tracks: tuple = ("Monza_Track",)


# ============================================================
# 차량 -- dynamic bicycle (CasADi), F1TENTH 실제 스펙
# min_turn_radius = wheelbase / tan(max_steer) = 0.33 / tan(0.4) = 0.78 m
# ============================================================
@dataclass
class VehicleConfig:
    wheelbase: float = 0.33      # [m] L = 앞바퀴~뒷바퀴
    length: float = 0.50         # [m] 충돌 판정 footprint
    width: float = 0.20          # [m] 충돌 판정 footprint
    max_steer: float = 0.40      # [rad]
    max_accel: float = 5.0       # [m/s^2]
    min_accel: float = -8.0      # [m/s^2]
    v_max: float = 5.0           # [m/s] F1TENTH 실내 상한
    lookahead: float = 1.0       # [m] Pure Pursuit lookahead. 0.6은 3~4 m/s에서 짧아 오버슈트 -> off_track 유발

    # --- dynamic bicycle 물리 파라미터 (BARC 값을 F1TENTH로 스케일) ---
    mass: float = 3.5                  # [kg] 배터리/센서 포함
    wheel_dist_front: float = 0.165    # [m] CoM~앞바퀴 = wheelbase/2
    wheel_dist_rear: float = 0.165     # [m] CoM~뒷바퀴
    yaw_inertia: float = 0.04          # [kg m^2] BARC 0.018을 질량·축거비로 스케일
    com_height: float = 0.06           # [m]
    wheel_friction: float = 0.8        # 실내 노면
    drag_coefficient: float = 0.0
    slip_coefficient: float = 0.9      # gp-repo가 실사용한 값

    @property
    def min_turn_radius(self) -> float:
        return self.wheelbase / math.tan(self.max_steer)


# ============================================================
# 초기 조건 -- ego가 상대보다 뒤, 좁게
# theta 차이(특히 block_gain)는 두 차가 밀착해 있을 때만 행동으로 드러나므로,
# 예측 구간(1.8s, ~5m 주행) 내내 상호작용이 유지되도록 좁게 잡는다.
# ============================================================
@dataclass
class InitConfig:
    delta_s: tuple = (0.5, 2.0)    # [m] s_opp - s_ego > 0 (상대가 앞).
                                   #     차량 길이 0.5m 기준 1~4대분 = 상호작용 사거리
    e_lat_frac: float = 0.3        # e_lat ~ U(-frac*half_width, +frac*half_width)
    e_psi: tuple = (-0.02, 0.02)   # [rad] 거의 트랙 접선 방향

    # --- 속도 매칭 (중요) ---
    # 초기 속도를 그 에피소드의 theta[v_target] 근처로 맞춘다.
    #   v0 ~ U(v_target - band, v_target + band)  (양쪽 각각 독립 추출)
    #
    # !! 고정 구간 v0 ~ U(2.0,3.0)을 쓰면 안 되는 이유 (실측으로 확인된 문제)
    #    상대 v_target이 2.0으로 뽑히고 ego가 3.0에서 출발하면 ego가 그냥 지나쳐
    #    버리고, 간격이 gap_desired를 넘으면 상대의 a_gap 항이 0이 되어 다시
    #    붙지 않는다. 그 결과 최근접 |Δs| 중앙값이 4.9m까지 벌어졌다.
    #    block_gain은 두 차가 밀착해야 행동으로 드러나므로, 이 상태로는
    #    z_O가 배울 신호가 데이터에 없다 (문제 1이 데이터 쪽에서 재현되는 셈).
    match_v0_to_theta: bool = True
    v0_band: float = 0.15          # [m/s] v_target 주변 폭 (0.3은 30s 누적 시 9m 드리프트)
    v0_fallback: tuple = (2.0, 3.0)  # match_v0_to_theta=False일 때만 사용


# ============================================================
# 데이터 수집 (E6)
#
# !! replan_interval == GenConfig.horizon (=18) 인 이유
#    ego가 고른 후보 궤적을 T스텝 "끝까지 실행"한다 (full commit).
#    이렇게 하면 계획 위치 == 실제 위치가 되어 target의 기준 좌표계 모호성이
#    사라진다. (interval < T 로 하면 t>interval 구간에서 ego가 계획을 이탈해
#    "무엇에 대한 상대 위치인가"가 애매해지고 라벨 노이즈가 생긴다)
#    부수 효과: 인접 샘플의 target 중복이 0 -> 실효 표본 수가 그대로 유지된다.
#
# !! ego 모드는 에피소드 단위로 고정
#    decision point마다 바꾸면 ego가 일관성 없이 움직여 H_t(특히 a_ego_prev)가
#    비현실적이 되고, 배치 시에는 학습된 RL 정책이 일관되게 운전하므로
#    train/test 불일치가 생긴다.
# ============================================================
@dataclass
class CollectConfig:
    n_episodes: int = 4000
    episode_steps: int = 300       # 30s @ dt=0.1 -> 평균 3 m/s에서 90m (~3랩)
    replan_interval: int = 18      # = GenConfig.horizon (full commit)

    # ego 후보 선택 정책 믹스 (에피소드 단위로 하나 고정)
    ego_mode_names: tuple = ("random", "heuristic", "aggressive")
    ego_mode_probs: tuple = (0.4, 0.4, 0.2)
    #   random     : feasible 후보 중 균등 추출          -> 입력 커버리지
    #   heuristic  : 중앙선 근접 + 진행량 + 충돌 회피     -> 현실적 주행
    #   aggressive : 최대 진행량                        -> 상호작용 유발

    # 에피소드 조기 종료 조건
    terminate_on_collision: bool = True   # 충돌 시 종료 (그 전까지의 샘플은 보존)
    terminate_off_track: bool = True      # 트랙 이탈 시 종료

    n_workers: int = 8
    seed: int = 0

    @property
    def samples_per_episode(self) -> int:
        """
        버퍼가 채워진 뒤(M스텝)부터, target T스텝이 들어갈 여유가 있는 구간까지.
        replan_interval == T 이므로 인접 샘플의 target은 겹치지 않는다.
        """
        usable = self.episode_steps - GenConfig().horizon - InfoConfig().M
        return max(0, usable // self.replan_interval)

    @property
    def total_samples(self) -> int:
        return self.n_episodes * self.samples_per_episode


# ============================================================
# 분할 -- 반드시 에피소드 단위
# 스텝 단위로 자르면 같은 theta가 train/val 양쪽에 나타나 encoder가 일반화 대신
# 그 theta를 암기할 수 있다 (정보 누수).
#
# held-out theta 구간: 학습 중 본 적 없는 성향에 일반화되는지 측정.
#   discrete theta에서는 불가능했고 continuous로 직행한 덕에 가능해진 실험.
#   생성은 전 범위 Uniform으로 하고, 분할 시점에 분류만 한다.
# ============================================================
@dataclass
class SplitConfig:
    val_frac: float = 0.2              # 에피소드 단위 비율

    heldout_axis: str = "block_gain"   # 이 축의 아래 구간을 학습에서 제외
    heldout_range: tuple = (0.30, 0.42)
    seed: int = 0


# ============================================================
# 학습 (E7)
# total_loss = lambda_pred * MDN_NLL + lambda_sup * MSE(theta_norm)
#
# !! lambda_sup은 두 항의 크기가 달라 직관으로 못 정한다.
#    NLL은 T*2=36차원 합이라 초기값 ~50, MSE는 4차원 정규화값이라 ~0.4.
#    두 항을 따로 로깅하고 aux 항이 total의 5~20%가 되도록 맞춘다.
#    lambda_sup=10 에서 실측 6.9% (검증됨). ablation 대상.
# ============================================================
@dataclass
class TrainConfig:
    lambda_pred: float = 1.0
    lambda_sup: float = 10.0

    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 256
    epochs: int = 200
    early_stop_patience: int = 15      # val loss 개선 없이 버티는 epoch 수
    lr_patience: int = 5               # ReduceLROnPlateau
    grad_clip: float = 5.0
    num_workers: int = 4
    seed: int = 0

    # 입력/타깃 정규화 (train split에서 계산해 저장)
    normalize_inputs: bool = True


# ============================================================
# 시뮬레이션 공통
# ============================================================
@dataclass
class SimConfig:
    dt: float = 0.1                    # GenConfig.dt와 일치해야 함
    seed: int = 0
