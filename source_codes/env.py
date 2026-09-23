"""
env.py -- Frenet 레이싱 시뮬레이터 (predictor 학습 데이터 생성용)

상태 표현은 gp-repo의 pytypes.VehicleState로 통일했다.
이유: 트랙(radius_arclength_track)과 동역학(CasadiDynamicBicycleFull)이 이 타입을
요구하고, 나중에 MPCC(E10)까지 붙이려면 어차피 통일해야 한다.
  - 종방향 위치  state.p.s
  - 횡방향 위치  state.p.x_tran      (이 코드에서 e_lat이라 부르는 값)
  - heading 오차 state.p.e_psi
  - 종방향 속도  state.v.v_long
  - 전방 곡률    state.lookahead.curvature[0:3]   (l=1.5m, dl=0.5m -> n=3)

구성 요소
---------
theta 유틸        : 연속 theta 샘플링 / 정규화 / coarse label 파생
make_track        : TrackConfig 기반 4종 트랙 생성기 (+ 평가용 Monza)
sample_init_states: ego가 상대보다 뒤, 좁게 배치
pure_pursuit_steer: 목표 e_lat -> 조향각. ego/상대 공용 저수준 컨트롤러
follow_reference  : ego 후보 궤적 tau_a 추종기 (E10의 MPCC로 대체될 자리)
OpponentPolicy    : 연속 theta로 파라미터화된 scripted 상대 정책 pi(.;theta)
select_candidate  : ego 후보 선택 (random / heuristic / aggressive)
RacingEnv         : reset/step. H_t 입력에 필요한 값을 그대로 반환
"""
from __future__ import annotations

import math
from typing import Optional, Tuple, List

import numpy as np

from source_codes.config import (
    OppConfig, TrackConfig, VehicleConfig, InitConfig, GenConfig, SimConfig, InfoConfig,
)
from source_codes.common.pytypes import VehicleState, VehicleActuation
from source_codes.common.tracks.track_lib import StraightTrack, CurveTrack, ChicaneTrack
from source_codes.common.tracks.track import get_track
from source_codes.dynamics.models.model_types import DynamicBicycleConfig
from source_codes.simulation.dynamics_simulator import DynamicsSimulator


# ============================================================
# 1. theta -- 상대 정책 파라미터
# ============================================================
def sample_theta(cfg: OppConfig, rng: np.random.Generator) -> np.ndarray:
    """
    theta ~ Uniform(box). 에피소드마다 1회만 호출하고 에피소드 내에서는 불변.

    theta가 에피소드마다 뽑히는 '변량'이어야 z_O가 의미를 갖는다.
    (H(theta)=0 이면 I(z_O;theta)=0 -- 관측에 정체 정보가 애초에 없다)

    returns: (4,) 원값 [gap_desired, v_target, accel_gain, block_gain]
    """
    return np.array([rng.uniform(lo, hi) for lo, hi in cfg.theta_bounds])


def normalize_theta(theta: np.ndarray, cfg: OppConfig) -> np.ndarray:
    """
    원값 -> [0,1]. aux head(E3)의 회귀 타깃.

    정규화가 필수인 이유: 축마다 범위가 다르다(gap 0.5~2.0 vs v 2.0~4.0).
    원값으로 MSE를 쓰면 범위가 큰 축이 loss를 지배한다.
    """
    lo = np.array([b[0] for b in cfg.theta_bounds])
    hi = np.array([b[1] for b in cfg.theta_bounds])
    return (np.asarray(theta) - lo) / (hi - lo)


def denormalize_theta(theta_norm: np.ndarray, cfg: OppConfig) -> np.ndarray:
    """[0,1] -> 원값. 해석/시각화용 역변환."""
    lo = np.array([b[0] for b in cfg.theta_bounds])
    hi = np.array([b[1] for b in cfg.theta_bounds])
    return lo + np.asarray(theta_norm) * (hi - lo)


def coarse_label(theta: np.ndarray, cfg: OppConfig) -> int:
    """
    block_gain을 3등분해 conservative/neutral/aggressive 인덱스를 붙인다.

    !! 학습에 쓰지 않는다. z_O scatter를 색으로 구분하는 등 시각화·해석 전용.
       "aggressive"는 theta가 아니라 theta 공간의 '영역'에 붙인 이름이라는 점을
       코드로 못박아두는 역할도 한다.
    """
    b = float(theta[3])
    e0, e1 = cfg.coarse_edges
    return 0 if b < e0 else (1 if b < e1 else 2)


# ============================================================
# 2. 트랙 생성기
# ============================================================
def make_track(track_type: str, cfg: TrackConfig, rng: np.random.Generator):
    """
    TrackConfig 기반으로 트랙 하나를 생성한다.

    [gp-repo 출처] barcgp/common/utils/scenario_utils.py 의
      ScenarioGenerator.genCurve() / genStraight() / genChicane()
    세 메서드의 랜덤화 로직을 하나로 합치고, 기하 값을 F1TENTH 스케일로 확대했다.
    트랙 클래스 자체(StraightTrack/CurveTrack/ChicaneTrack)는 gp-repo의
      barcgp/common/tracks/track_lib.py 를 무수정 포팅해 그대로 쓴다.
    (검증: curve 타입 = 32.0 m, chicane = 36.5 m)

    curve_length 하한 s_min = 0.5*width*|alpha|*1.05 도 gp-repo genCurve()의
    공식을 폭만 바꿔 재사용한 것이다. 이 가드가 최대 선회각에서도 커브 반경
    >= width/2 = 0.75 m 를 보장한다 (min_turn_radius 0.78 m 경계).
    없으면 물리적으로 주행 불가능한 트랙이 생성된다.
    """
    w, slack = cfg.width, cfg.slack

    if track_type == "straight":
        return StraightTrack(length=cfg.straight_length, width=w, slack=slack)

    if track_type in ("curve", "corner_only"):
        alpha = rng.uniform(*cfg.curve_swept_angle) * rng.choice([-1.0, 1.0])
        s_min = 0.5 * w * abs(alpha) * 1.05
        curve_len = rng.uniform(s_min, 2.0 * s_min)
        enter = cfg.curve_enter if track_type == "curve" else cfg.corner_enter
        exit_ = cfg.curve_exit if track_type == "curve" else cfg.corner_exit
        return CurveTrack(enter_straight_length=enter,
                          curve_length=curve_len,
                          curve_swept_angle=alpha,
                          exit_straight_length=exit_,
                          width=w, slack=slack, ccw=False)

    if track_type == "chicane":
        d = rng.choice([-1.0, 1.0])                 # S자 방향
        a1 = d * rng.uniform(*cfg.chicane_swept_angle)
        a2 = d * rng.uniform(*cfg.chicane_swept_angle)
        return ChicaneTrack(enter_straight_length=cfg.chicane_enter,
                            curve1_length=cfg.chicane_curve1, curve1_swept_angle=a1,
                            mid_straight_length=cfg.chicane_mid,
                            curve2_length=cfg.chicane_curve2, curve2_swept_angle=a2,
                            exit_straight_length=cfg.chicane_exit,
                            width=w, slack=slack, mirror=False)

    if track_type in cfg.eval_only_tracks:
        return get_track(track_type)                # 평가 전용 (학습에 쓰지 않음)

    raise ValueError(f"unknown track_type: {track_type!r}")


def sample_track(cfg: TrackConfig, rng: np.random.Generator):
    """학습용 트랙 종류를 균등 추출해 생성. (종류, 트랙객체) 반환."""
    t = str(rng.choice(cfg.types))
    return t, make_track(t, cfg, rng)


def delta_s(track, s_ego: float, s_opp: float) -> float:
    """
    종방향 간격 (>0 이면 상대가 앞). 폐곡선에서 랩을 넘어갈 때를 대비해
    트랙 길이의 절반을 기준으로 wrap 한다.
    """
    d = s_opp - s_ego
    if not getattr(track, "circuit", True):
        return d
    L = track.track_length
    while d > L / 2:
        d -= L
    while d < -L / 2:
        d += L
    return d


# ============================================================
# 3. 초기 조건
# ============================================================
def sample_init_states(track, cfg: InitConfig, rng: np.random.Generator,
                       theta: Optional[np.ndarray] = None,
                       s_offset: float = 1.0) -> Tuple[VehicleState, VehicleState]:
    """
    ego가 상대보다 뒤, 좁게 배치하고 두 차의 초기 속도를 맞춘다.

    [gp-repo 출처] barcgp/common/utils/scenario_utils.py 의
      ScenarioGenerator.randomInit() + barcgp/h2h_configs.py 의
      egoMin/egoMax/tarMin/tarMax 패턴을 가져왔다.
      (gp-repo는 tar s=0.9~1.2 / ego s=0.2~0.4 -> delta_s 0.5~1.0)
      우리는 그 구조를 InitConfig로 옮기고 속도 매칭을 추가했다.

    ---- 왜 좁게 두는가 ----
    theta 차이(특히 block_gain)는 두 차가 밀착해 있을 때만 행동으로 드러난다.
    예측 구간 1.8s 동안 ~5m를 주행하므로 delta_s를 0.5~2.0m로 두면 구간 내내
    상호작용이 유지된다. 멀리 떨어뜨리면 H_t에 theta 정보가 0이 되어
    z_O가 배울 것이 없어진다.

    ---- 왜 속도를 theta[v_target]에 맞추는가 (실측으로 확인된 문제) ----
    고정 구간 v0 ~ U(2.0,3.0)을 쓰면, 상대 v_target이 2.0으로 뽑히고 ego가
    3.0에서 출발할 때 ego가 그냥 지나쳐 버린다. 그리고 간격이 gap_desired를
    넘으면 OpponentPolicy의 a_gap 항이 0이 되어 다시 붙지 않는다.
    그 결과 최근접 |delta_s| 중앙값이 4.9m까지 벌어졌다 (24 에피소드 실측).
    두 차를 v_target 근처에서 출발시키면 "나란히 달리다 추월 시도"라는
    현실적이고 상호작용이 유지되는 상황이 된다.
      theta가 None이면 cfg.v0_fallback을 쓴다 (매칭 없이 비교하는 ablation용).

    returns: (ego_state, opp_state) -- s/x_tran/e_psi/v_long 및 전역 x,y,psi 초기화됨
    """
    half_w = track.track_width / 2.0
    lat = cfg.e_lat_frac * half_w

    ds = rng.uniform(*cfg.delta_s)                  # s_opp - s_ego > 0

    def draw_v0() -> float:
        """초기 속도 추출. 양쪽 각각 독립적으로 뽑아 약간의 속도차는 남긴다."""
        if cfg.match_v0_to_theta and theta is not None:
            v_t = float(theta[1])                   # theta[1] = v_target
            return float(rng.uniform(v_t - cfg.v0_band, v_t + cfg.v0_band))
        return float(rng.uniform(*cfg.v0_fallback))

    ego = VehicleState(t=0.0)
    ego.p.s = s_offset
    ego.p.x_tran = rng.uniform(-lat, lat)
    ego.p.e_psi = rng.uniform(*cfg.e_psi)
    ego.v.v_long = draw_v0()

    opp = VehicleState(t=0.0)
    opp.p.s = s_offset + ds
    opp.p.x_tran = rng.uniform(-lat, lat)
    opp.p.e_psi = rng.uniform(*cfg.e_psi)
    opp.v.v_long = draw_v0()

    for st in (ego, opp):
        track.local_to_global_typed(st)             # s,x_tran,e_psi -> x,y,psi
        track.update_curvature(st)                  # lookahead.curvature[0:3] 채움
    return ego, opp


# ============================================================
# 4. 저수준 컨트롤러
# ============================================================
def pure_pursuit_steer(state: VehicleState, e_lat_target: float,
                       cfg: VehicleConfig, half_width: float) -> float:
    """
    목표 횡위치 e_lat_target -> 조향각 u_steer [rad].
    ego와 상대가 공용으로 쓰는 저수준 컨트롤러 (Pure Pursuit).

    상위 정책들은 모두 "어느 횡위치로 갈지"만 지시하고, 실제 조향 변환은 여기서
    한 번만 처리한다. 덕분에 OpponentPolicy는 물리와 분리된 순수 성향 로직이 된다.
    """
    e_lat_target = float(np.clip(e_lat_target, -half_width, half_width))
    alpha = math.atan2(e_lat_target - state.p.x_tran, cfg.lookahead) - state.p.e_psi
    delta = math.atan2(2.0 * cfg.wheelbase * math.sin(alpha), cfg.lookahead)
    return float(np.clip(delta, -cfg.max_steer, cfg.max_steer))


def follow_reference(state: VehicleState, tau: np.ndarray, k: int,
                     veh: VehicleConfig, half_width: float, dt: float,
                     kp_speed: float = 2.0) -> Tuple[float, float]:
    """
    ego가 확정한 후보 궤적 tau(T,2)=[s, e_lat]의 k번째 스텝을 추종한다.

    !! 이 함수가 E10(MPCC)으로 대체될 자리다.
       지금은 (종방향 P제어 + 횡방향 Pure Pursuit)의 최소 추종기로 대신한다.

    returns: (u_a, u_steer)
    """
    k_next = min(k + 1, len(tau) - 1)
    v_ref = (tau[k_next, 0] - tau[k, 0]) / dt          # 계획의 종방향 속도
    u_a = float(np.clip(kp_speed * (v_ref - state.v.v_long), veh.min_accel, veh.max_accel))
    u_steer = pure_pursuit_steer(state, tau[k, 1], veh, half_width)
    return u_a, u_steer


# ============================================================
# 5. 상대 정책  pi(.;theta)
# ============================================================
class OpponentPolicy:
    """
    연속 theta로 파라미터화된 scripted 상대 정책.

    theta = (gap_desired, v_target, accel_gain, block_gain)
      gap_desired : 유지하려는 종방향 간격 [m]
      v_target    : 목표 속도 [m/s]
      accel_gain  : 속도 오차에 대한 가속 반응 세기
      block_gain  : ego의 e_lat을 따라가는 정도 [0~1] -- "공격성"의 정의 그 자체
                      e_lat_target = (1-block_gain)*lane_pref + block_gain*ego.e_lat
                    = "actively obstructs the EV by minimizing the lateral
                       distance between OV and EV"

    !! 이 정책은 학습하지 않는다(Stage 1). ego 쪽(encoder/predictor/decision)만
       학습한다. 상대에게 필요한 것은 '다양성'이고 '학습'이 아니다 --
       다양성은 theta를 에피소드마다 뽑는 것으로 확보된다.
    """

    def __init__(self, theta: np.ndarray, cfg: OppConfig, veh: VehicleConfig,
                 track, rng: np.random.Generator):
        self.theta = np.asarray(theta, dtype=float)
        self.gap_desired, self.v_target, self.accel_gain, self.block_gain = self.theta
        self.cfg, self.veh, self.track, self.rng = cfg, veh, track, rng
        self.half_width = track.track_width / 2.0

        # 횡방향 목표의 rate limit용 상태 (아래 act() 주석 참고)
        self._e_target_prev = cfg.lane_pref

        # 상대가 실제로 갈 수 있는 횡위치 한계.
        # half_width에서 차폭 절반과 추종 오차 마진을 뺀다. 이걸 안 하면
        # pure pursuit 오버슈트가 트랙 폭을 넘어 off_track으로 에피소드가 죽는다.
        self.e_limit = max(0.05, self.half_width - veh.width / 2.0 - cfg.e_target_margin)

    def act(self, opp: VehicleState, ego: VehicleState) -> Tuple[float, float]:
        """
        returns: (u_a, u_steer) -- dynamic bicycle 모델의 입력

        [종방향] 목표속도 추종 + gap_desired를 setpoint로 하는 대칭 P제어

        !! 대칭으로 만든 이유 (실측 진단)
           원래는 gap < gap_desired일 때만 가속하고 gap > gap_desired일 때
           a_gap = 0 이었다. 즉 gap_desired가 setpoint가 아니라 '하한'으로만
           작동했다. 그 결과 초기 속도차 v0_band가 30초 동안 누적되어
           (0.3 m/s x 30s = 9 m) 두 차가 벌어지고, 최근접 |Δs| 중앙값이
           4.7m까지 올라갔다. 두 차가 떨어지면 block_gain이 행동으로 드러나지
           않으므로 z_O가 배울 신호가 데이터에서 사라진다.
           대칭 P제어로 바꾸면 gap_desired가 진짜 setpoint가 되어
             gap > desired -> 감속(ego가 따라오게)
             gap < desired -> 가속(벌림)
           이 되고, 두 차가 계속 맞물려 있게 된다.
           blocking 상대의 목적(ego 앞에 붙어 진로 방해)에도 부합하고,
           gap_desired가 데이터에서 식별 가능해져 probe에도 유리하다.

        [횡방향] 선호 라인과 ego 추적(blocking)의 가중 혼합 + rate limit

        !! rate limit을 넣은 이유 (실측 진단)
           e_target이 ego.p.x_tran을 직접 따라가므로, ego가 후보를 바꿀 때마다
           목표가 튀고 pure pursuit이 진동하며 오버슈트한다. 측정 결과 상대의
           |e_lat| 최대가 중앙값 0.757 m로 half_width 0.75를 넘어 off_track의
           원인 11/12가 상대였다 (ego는 1/12).
           실제 운전자도 라인을 순간이동시키지 않으므로, 1차 저역통과로
           목표 변화율을 제한하는 것이 물리적으로도 타당하다.
        """
        gap = delta_s(self.track, ego.p.s, opp.p.s)      # >0 이면 상대가 앞

        # --- 종방향 ---
        a_speed = self.accel_gain * (self.v_target - opp.v.v_long)
        a_gap = -self.cfg.gap_gain * (gap - self.gap_desired)   # 대칭 P제어
        if gap <= 0.0:
            # 추월당한 상태: 되짚어 가속 (setpoint 항보다 강하게)
            a_gap = self.cfg.overtaken_gain * min(-gap, 3.0)
        a_gap = float(np.clip(a_gap, -self.cfg.gap_accel_limit, self.cfg.gap_accel_limit))
        u_a = a_speed + a_gap

        # --- 횡방향 ---
        e_raw = (1.0 - self.block_gain) * self.cfg.lane_pref + self.block_gain * ego.p.x_tran
        e_raw = float(np.clip(e_raw, -self.e_limit, self.e_limit))
        a = self.cfg.e_target_smooth                      # 0=고정, 1=즉시 추종
        e_target = (1.0 - a) * self._e_target_prev + a * e_raw
        self._e_target_prev = e_target

        if self.cfg.noise_std > 0.0:
            u_a += self.rng.normal(0.0, self.cfg.noise_std)
            e_target += self.rng.normal(0.0, self.cfg.noise_std * 0.5)

        u_a = float(np.clip(u_a, self.veh.min_accel, self.veh.max_accel))
        u_steer = pure_pursuit_steer(opp, e_target, self.veh, self.e_limit)
        return u_a, u_steer


# ============================================================
# 6. ego 후보 선택 -- 데이터 수집용 (E8 Decision의 임시 stand-in)
# ============================================================
def select_candidate(candidates: List[np.ndarray], mode: str,
                     ego: VehicleState, opp: VehicleState, track,
                     rng: np.random.Generator) -> int:
    """
    후보 리스트에서 하나를 골라 그 인덱스를 반환한다.

    !! 모드는 에피소드 단위로 고정해서 쓴다 (CollectConfig.ego_mode_probs).
       decision point마다 바꾸면 ego가 일관성 없이 움직여 H_t(특히 a_ego_prev)가
       비현실적이 되고, 배치 시에는 학습된 RL 정책이 일관되게 운전하므로
       train/test 불일치가 생긴다.

    mode
    ----
    random     : feasible 후보 중 균등 추출. predictor 입력 커버리지 확보용
    heuristic  : 중앙선 근접 + 진행량 + 상대 등속예측 회피. 현실적 주행
    aggressive : 최대 진행량. 상호작용(상대의 blocking 반응)을 유발
    """
    if len(candidates) == 0:
        return -1

    if mode == "random":
        return int(rng.integers(len(candidates)))

    if mode == "aggressive":
        prog = [c[-1, 0] - c[0, 0] for c in candidates]        # 종방향 진행량
        return int(np.argmax(prog))

    if mode == "heuristic":
        ds0 = delta_s(track, ego.p.s, opp.p.s)
        scores = []
        for c in candidates:
            prog = c[-1, 0] - c[0, 0]
            center = -abs(c[-1, 1])                            # 중앙선 근접 선호
            # 상대를 등속 직진으로 가정한 최근접 거리 (간단한 회피 항)
            opp_s = np.array([ds0 + opp.v.v_long * 0.1 * i for i in range(len(c))])
            clearance = np.min(np.hypot(c[:, 0] - c[0, 0] - opp_s, c[:, 1] - opp.p.x_tran))
            scores.append(1.0 * prog + 0.5 * center + 1.0 * min(clearance, 1.0))
        return int(np.argmax(scores))

    raise ValueError(f"unknown ego mode: {mode!r}")


def sample_ego_mode(cfg, rng: np.random.Generator) -> str:
    """CollectConfig.ego_mode_probs(40/40/20)에서 모드 하나를 뽑는다."""
    return str(rng.choice(cfg.ego_mode_names, p=cfg.ego_mode_probs))


# ============================================================
# 7. 환경
# ============================================================
class RacingEnv:
    """
    최소 기능 레이싱 환경 -- predictor 학습 데이터를 쌓기 위한 롤아웃 루프.

    [gp-repo 출처] scripts/gen_training_data.py 의 runSimulation() 루프 구조.
      원본: 두 대의 MPCC 컨트롤러 -> 각자 step() -> track.update_curvature() ->
            상태 로깅. 그리고 barcgp/simulation/dynamics_simulator.py 의
            DynamicsSimulator를 차량별로 하나씩 들고 도는 패턴.
      차이: 상대 컨트롤러를 MPCC 대신 OpponentPolicy(연속 theta scripted)로,
            ego는 후보 궤적 추종(follow_reference)으로 바꿨다.
            MPCC는 E10(action)에서 ego 쪽에만 붙일 예정.

    한 에피소드 = 트랙 1개 + theta 1개 + ego 모드 1개로 고정.
    step()은 HistoryBuffer.push()가 요구하는 값을 그대로 반환한다:
        ego_state, opp_state, a_ego_prev, kappa(3개)

    !! 트랙 길이로 종료하지 않는다 (랩 wrap 허용).
       gp-repo는 s >= 1.9*track_length에서 break하는데, 그러면 corner_only(7.5m)
       같은 짧은 트랙에서 에피소드가 2~3초에 끝나 샘플이 1~2개밖에 안 나온다.
       track.get_curvature()가 s를 [0, track_length)로 wrap하고 delta_s()도
       wrap하므로, Frenet feature만 쓰는 데이터 생성에는 랩을 돌려도 문제없다.
       따라서 episode_steps가 실제 상한이 된다.
    """

    def __init__(self, track, theta: np.ndarray,
                 opp_cfg: OppConfig, veh_cfg: VehicleConfig,
                 sim_cfg: SimConfig, rng: np.random.Generator):
        self.track = track
        self.theta = theta
        self.veh = veh_cfg
        self.sim = sim_cfg
        self.rng = rng
        self.half_width = track.track_width / 2.0

        # dynamic bicycle (CasADi). ego/상대 각각 별도 시뮬레이터 인스턴스
        dyn = DynamicBicycleConfig(
            dt=sim_cfg.dt, model_name="dynamic_bicycle_full",
            wheel_dist_front=veh_cfg.wheel_dist_front,
            wheel_dist_rear=veh_cfg.wheel_dist_rear,
            mass=veh_cfg.mass, yaw_inertia=veh_cfg.yaw_inertia,
            com_height=veh_cfg.com_height, wheel_friction=veh_cfg.wheel_friction,
            drag_coefficient=veh_cfg.drag_coefficient,
            slip_coefficient=veh_cfg.slip_coefficient,
        )
        self.ego_sim = DynamicsSimulator(0.0, dyn, track=track)
        self.opp_sim = DynamicsSimulator(0.0, dyn, track=track)
        self.opp_policy = OpponentPolicy(theta, opp_cfg, veh_cfg, track, rng)

        self.ego: Optional[VehicleState] = None
        self.opp: Optional[VehicleState] = None
        self.a_ego_prev: float = 0.0
        self.t: float = 0.0
        self.step_count: int = 0

    # --------------------------------------------------------
    def reset(self, init_cfg: InitConfig):
        """
        초기 상태 배치 후 첫 관측을 반환.
        self.theta를 넘겨 두 차의 초기 속도를 v_target에 맞춘다 (상호작용 유지).
        """
        self.ego, self.opp = sample_init_states(self.track, init_cfg, self.rng,
                                                theta=self.theta)
        self.a_ego_prev = 0.0
        self.t = 0.0
        self.step_count = 0
        return self.observe()

    def observe(self) -> dict:
        """
        HistoryBuffer.push()에 그대로 넘길 수 있는 관측 묶음.
        kappa는 상대(예측 대상)의 전방 곡률 3개를 쓴다.
        """
        return dict(
            ego_state=self.ego,
            opp_state=self.opp,
            a_ego_prev=self.a_ego_prev,
            kappa=np.array(self.opp.lookahead.curvature[:3], dtype=float),
        )

    # --------------------------------------------------------
    def step(self, u_ego: Tuple[float, float]):
        """
        ego의 제어입력 (u_a, u_steer)를 받아 두 차량을 dt만큼 전진시킨다.
        상대의 입력은 OpponentPolicy가 내부에서 생성한다.

        returns: (obs, done, info)
          done: 충돌 / 트랙 이탈 시 True
        """
        u_a_opp, u_steer_opp = self.opp_policy.act(self.opp, self.ego)

        self.ego.u.u_a, self.ego.u.u_steer = float(u_ego[0]), float(u_ego[1])
        self.opp.u.u_a, self.opp.u.u_steer = u_a_opp, u_steer_opp

        self.ego_sim.step(self.ego)
        self.opp_sim.step(self.opp)

        self.track.update_curvature(self.ego)
        self.track.update_curvature(self.opp)

        self.a_ego_prev = float(u_ego[0])
        self.t += self.sim.dt
        self.step_count += 1
        self.ego.t = self.opp.t = self.t

        collided = self.check_collision()
        off = self.check_off_track()
        info = dict(collision=collided, off_track=off,
                    delta_s=delta_s(self.track, self.ego.p.s, self.opp.p.s))
        return self.observe(), (collided or off), info

    # --------------------------------------------------------
    def check_collision(self) -> bool:
        """footprint 겹침 판정 (종/횡 각각 두 차량 크기의 평균 이내)."""
        ds = abs(delta_s(self.track, self.ego.p.s, self.opp.p.s))
        de = abs(self.ego.p.x_tran - self.opp.p.x_tran)
        return ds < self.veh.length and de < self.veh.width

    def check_off_track(self) -> bool:
        """어느 한 대라도 트랙 폭을 벗어났는지."""
        return (abs(self.ego.p.x_tran) > self.half_width
                or abs(self.opp.p.x_tran) > self.half_width)
