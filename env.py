"""
env.py — research_2 전용 Frenet 레이싱 시뮬레이터

marl_research/env.py 의 OvalTrack / Vehicle / PersonalityConfig 구조를 참고하되,
research_2는 Generation ~ Decision이 전부 Frenet (s, e_lat) 공간에서 돌아가므로
Cartesian 동역학(Pacejka + RK4)과 KDTree 변환은 걷어내고 Frenet 점질량으로 축약했다.

Components
----------
FrenetTrack    – s 기반 곡률 조회, 시각화용 centerline, Δs wrap
VehicleState   – (s, e_lat, v, a) — information/generation/visualization이 모두 쓰는 상태
FrenetVehicle  – 종방향 적분 + 횡방향 1차 지연 추종
OpponentPolicy – 성향(aggressive/conservative/blocker)별 scripted 정책 ← Inference의 학습 신호 원천
RacingEnv      – reset/step + HistoryBuffer 입력에 필요한 값(kappa, a_ego_prev) 제공
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from config import (TrackConfig, VehicleConfig, OppConfig, SimConfig,
                    PERSONALITY_PRESETS)

# ============================================================
# 1. Track — Frenet 전용
# ============================================================
class FrenetTrack:
    """
    Oval = 직선 2개 + 반원 2개. 여기서는 (x,y)가 필요 없고 '어느 s에서 곡률이 얼마인가'만 필요하다.
      구간 1: s ∈ [0, SL)               → κ = 0
      구간 2: s ∈ [SL, SL+πR)           → κ = +1/R
      구간 3: s ∈ [SL+πR, 2SL+πR)       → κ = 0
      구간 4: s ∈ [2SL+πR, 2SL+2πR)     → κ = +1/R
    """

    def __init__(self, cfg: TrackConfig):
        self.cfg = cfg
        self.width = cfg.width
        self.half_width = cfg.width / 2.0
        self.length = cfg.track_length

        SL, R = cfg.straight_length, cfg.curve_radius
        self._b1 = SL                       # 직선1 끝
        self._b2 = SL + math.pi * R         # 곡선1 끝
        self._b3 = 2 * SL + math.pi * R     # 직선2 끝
        self._kappa_curve = 1.0 / R

        #* 시각화용 centerline: Frenet 뷰이므로 (s, 0). visualization.TrackLayer가 그대로 쓴다.
        # n_laps_visual 바퀴치를 미리 만들어둬서 s가 누적돼도 그림이 끊기지 않게 한다.
        s_max = self.length * cfg.n_laps_visual
        s_grid = np.arange(0.0, s_max, cfg.centerline_ds)
        self.centerline = np.stack([s_grid, np.zeros_like(s_grid)], axis=1)  # (N, 2)

        self._build_cartesian_centerline()

    # ------------------------------------------------------------
    # Cartesian(x, y) 오벌 형상 — marl_research/env.py의 OvalTrack._build_centerline를
    # Frenet 전용으로 축약한 버전. cartesian_to_frenet(KDTree)는 필요 없으므로 뺐고,
    # 반대 방향(s, e_lat) -> (x, y)만 필요해서 그 방향만 구현한다.
    #   직선1: (0,0) -> (SL,0),               heading=0
    #   반원1: center=(SL,R), θ∈[-π/2, π/2],   heading=θ+π/2
    #   직선2: (SL,2R) -> (0,2R),              heading=π
    #   반원2: center=(0,R),  θ∈[π/2, 3π/2],   heading=θ+π/2
    # ------------------------------------------------------------
    def _build_cartesian_centerline(self):
        SL, R, ds = self.cfg.straight_length, self.cfg.curve_radius, self.cfg.centerline_ds
        pts = []
        s = 0.0

        def add(px, py, heading):
            nonlocal s
            pts.append([px, py, heading, s])
            s += ds

        n1 = max(int(round(SL / ds)), 1)
        for i in range(n1):
            add(i * ds, 0.0, 0.0)

        arc_len = math.pi * R
        n2 = max(int(round(arc_len / ds)), 1)
        for i in range(n2 + 1):
            theta = -math.pi / 2 + (i / n2) * math.pi
            add(SL + R * math.cos(theta), R + R * math.sin(theta), theta + math.pi / 2)

        n3 = max(int(round(SL / ds)), 1)
        for i in range(1, n3):
            add(SL - i * ds, 2.0 * R, math.pi)

        n4 = max(int(round(arc_len / ds)), 1)
        for i in range(n4 + 1):
            theta = math.pi / 2 + (i / n4) * math.pi
            add(R * math.cos(theta), R + R * math.sin(theta), theta + math.pi / 2)

        pts = np.array(pts, dtype=np.float64)
        self._cart_s = pts[:, 3]
        self._cart_x = pts[:, 0]
        self._cart_y = pts[:, 1]
        self._cart_heading = pts[:, 2]
        self.centerline_xy = pts[:, :2]                 # (N, 2), 시각화용 실제 오벌 centerline

    # 트랙 위 한 바퀴 centerline을 e_lat만큼 법선방향(왼쪽 +)으로 평행이동 — 경계선(edge) 그리기용
    def offset_centerline_xy(self, e_lat: float) -> np.ndarray:
        nx = -np.sin(self._cart_heading)
        ny = np.cos(self._cart_heading)
        return np.stack([self._cart_x + e_lat * nx, self._cart_y + e_lat * ny], axis=1)

    # Frenet (s, e_lat) -> Cartesian (x, y, heading). s는 자동으로 wrap된다.
    def frenet_to_cartesian(self, s: float, e_lat: float) -> Tuple[float, float, float]:
        s_mod = s % self.length
        x_c = float(np.interp(s_mod, self._cart_s, self._cart_x))
        y_c = float(np.interp(s_mod, self._cart_s, self._cart_y))
        heading = float(np.interp(s_mod, self._cart_s, self._cart_heading))
        x = x_c - e_lat * math.sin(heading)
        y = y_c + e_lat * math.cos(heading)
        return x, y, heading

    # Track Setting : 특정 s에서의 곡률 (s는 자동으로 wrap)
    def get_curvature(self, s: float) -> float:
        s = s % self.length
        if s < self._b1:
            return 0.0
        if s < self._b2:
            return self._kappa_curve
        if s < self._b3:
            return 0.0
        return self._kappa_curve

    # HistoryBuffer에 들어가는 kappa — '지금'이 아니라 zeta[m] 앞의 곡률을 본다 (prediction)
    def lookahead_curvature(self, s: float, zeta: float = 5.0) -> float:
        return self.get_curvature(s + zeta)

    # 트랙이 닫힌 루프이므로 Δs는 wrap 해서 [-L/2, L/2)로 계산
    def delta_s(self, s_from: float, s_to: float) -> float:
        d = (s_to - s_from) % self.length
        if d > self.length / 2:
            d -= self.length
        return d

    # 차선 밖으로 나갔는지 여부 (e_lat > half_width)
    def is_off_track(self, e_lat: float) -> bool:
        return abs(e_lat) > self.half_width


class StraightTrack:
    """
    곡률이 없는 단순 직선 트랙. FrenetTrack과 동일한 public 인터페이스를 그대로 구현해서
    (centerline_xy, offset_centerline_xy, frenet_to_cartesian, get_curvature,
     lookahead_curvature, delta_s, is_off_track, half_width) — RacingEnv/Vehicle/
    visualization 어디서도 FrenetTrack과 구분 없이 바꿔 끼울 수 있다 (duck typing).

    직선이라 '한 바퀴'라는 개념이 없으므로 delta_s는 wrap하지 않고 그냥 차분이다.
    """

    def __init__(self, cfg: TrackConfig):
        self.cfg = cfg
        self.width = cfg.width
        self.half_width = cfg.width / 2.0
        self.length = cfg.straight_track_length

        s_grid = np.arange(0.0, self.length, cfg.centerline_ds)
        self.centerline = np.stack([s_grid, np.zeros_like(s_grid)], axis=1)

        self._cart_s = s_grid
        self._cart_x = s_grid.copy()
        self._cart_y = np.zeros_like(s_grid)
        self._cart_heading = np.zeros_like(s_grid)
        self.centerline_xy = np.stack([self._cart_x, self._cart_y], axis=1)

    def offset_centerline_xy(self, e_lat: float) -> np.ndarray:
        return np.stack([self._cart_x, self._cart_y + e_lat], axis=1)

    def frenet_to_cartesian(self, s: float, e_lat: float) -> Tuple[float, float, float]:
        return float(s), float(e_lat), 0.0

    def get_curvature(self, s: float) -> float:
        return 0.0

    def lookahead_curvature(self, s: float, zeta: float = 5.0) -> float:
        return 0.0

    # 직선이라 wrap 없음 — 그냥 s_to - s_from
    def delta_s(self, s_from: float, s_to: float) -> float:
        return s_to - s_from

    def is_off_track(self, e_lat: float) -> bool:
        return abs(e_lat) > self.half_width


def make_track(cfg: TrackConfig):
    """ cfg.shape에 따라 맞는 Track 구현체를 만든다. """
    if cfg.shape == "oval":
        return FrenetTrack(cfg)
    if cfg.shape == "straight":
        return StraightTrack(cfg)
    raise ValueError(f"unknown track shape '{cfg.shape}' (oval | straight)")


# ============================================================
# 2. Vehicle — Frenet 점질량
# ============================================================
@dataclass
class VehicleState:
    """ information.HistoryBuffer / generation.Generation / visualization.VehicleLayer 가 공유하는 상태 """
    s: float = 0.0       # 종방향 위치 [m] (누적, wrap 안 함 — 궤적 생성/플롯이 연속이어야 하므로)
    e_lat: float = 0.0   # 횡방향 위치 [m] (>0 왼쪽)
    v: float = 0.0       # 종방향 속도 [m/s]
    a: float = 0.0       # 종방향 가속도 [m/s^2] (quintic 초기조건에 필요)

# Vehicle Dynamics
class FrenetVehicle:
    """
    종방향: v += a*dt, s += v*dt  (a는 명령값을 그대로, 물리 한계로만 clip)
    횡방향: 목표 e_lat으로 1차 지연 추종 — 조향 대신 '횡속도 명령'으로 근사
    """

    def __init__(self, cfg: VehicleConfig, track):
        # track: FrenetTrack | StraightTrack — half_width/delta_s 등 공통 인터페이스만 씀
        self.cfg = cfg
        self.track = track
        self.state = VehicleState()
        self.e_lat_target = 0.0

    def reset(self, s0: float, v0: float, e_lat0: float = 0.0):
        self.state = VehicleState(s=s0, e_lat=e_lat0, v=v0, a=0.0)
        self.e_lat_target = e_lat0

    #!🌟 STEP — a_cmd [m/s^2], e_lat_target [m] 를 받아 dt만큼 전진
    def step(self, a_cmd: float, e_lat_target: float, dt: float) -> VehicleState:
        c = self.cfg
        st = self.state

        # 종방향
        a = float(np.clip(a_cmd, c.max_decel, c.max_accel))
        v = float(np.clip(st.v + a * dt, c.v_min, c.v_max))
        s = st.s + v * dt

        # 횡방향: 1차 지연(tau) 추종 + 횡속도 제한
        e_target = float(np.clip(e_lat_target, -self.track.half_width, self.track.half_width))
        v_lat = float(np.clip((e_target - st.e_lat) / c.lat_tau, -c.max_lat_speed, c.max_lat_speed))
        e_lat = float(np.clip(st.e_lat + v_lat * dt, -self.track.half_width, self.track.half_width))

        self.state = VehicleState(s=s, e_lat=e_lat, v=v, a=a)
        self.e_lat_target = e_target
        return self.state


# ============================================================
# 3. Opponent policy — 연속 성향(personality) 기반 scripted 정책
#    ★ 이게 Inference가 추론해야 할 '숨은 타입'의 실체다.
#
#    [변경점] 예전에는 PERSONALITIES 딕셔너리에서 이름표 하나를 골라
#    (gap_desired=1.5 / block_gain=0.9 …) 같은 고정 상수 묶음을 통째로 가져왔다.
#    → 성향이 3개 점으로 이산화돼 있어서, belief가 배울 수 있는 것도 '3분류'뿐이었다.
#
#    지금은 성향이 연속 벡터 p = [p_aggr, p_block] ∈ [0,1]^2 이고,
#    act() 안에서 p → (gap_desired, v_target, accel_gain, block_gain) 으로 선형 보간된다.
#    같은 코드가 p=(0.05,0.0)이면 conservative처럼, p=(0.95,0.2)면 aggressive처럼 굴러간다.
# ============================================================
def _lerp(lo: float, hi: float, t: float) -> float:
    return lo + (hi - lo) * t


class OpponentPolicy:
    """
    personality p = [p_aggr, p_block] ∈ [0,1]^2
      p_aggr  → 종방향: gap_desired ↓, v_target ↑, accel_gain ↑   (클수록 공격적)
      p_block → 횡방향: block_gain                                  (클수록 ego를 미러링)

    ★ 공격성의 정의가 코드 안에 명시적으로 박혀 있는 지점이 아래 gap_desired / block_gain 두 줄이다.
      (예전 코드에서는 이 값이 config 상수라 '어떤 축이 공격성인지'가 코드에 안 드러났다.)
    """

    def __init__(self,
                 cfg: OppConfig,
                 track,
                 rng: np.random.Generator,
                 personality: Optional[np.ndarray] = None):
        self.cfg = cfg
        self.track = track
        self.rng = rng


        if personality is None:
            personality = np.array([0.5, 0.5], dtype=np.float32)
        self.p = np.clip(np.asarray(personality, dtype=np.float32), 0.0, 1.0)

        #* p → 정책 파라미터 (에피소드 내내 고정이므로 __init__에서 한 번만 계산)
        p_aggr, p_block = float(self.p[0]), float(self.p[1])
        self.gap_desired = _lerp(cfg.gap_desired_lo, cfg.gap_desired_hi, p_aggr)  # 공격적일수록 작게
        self.v_target    = _lerp(cfg.v_target_lo,    cfg.v_target_hi,    p_aggr)
        self.accel_gain  = _lerp(cfg.accel_gain_lo,  cfg.accel_gain_hi,  p_aggr)
        self.block_gain  = p_block                                                # 그대로 [0,1]
        self.lane_pref   = cfg.lane_pref

    def act(self, opp: VehicleState, ego: VehicleState) -> Tuple[float, float]:
        """ return (a_cmd, e_lat_target) """
        c = self.cfg
        gap = self.track.delta_s(ego.s, opp.s)   # >0 이면 상대가 앞

        #* 종방향: 목표속도 추종 + 원하는 간격(gap_desired) 유지
        #  p_aggr가 크면 gap_desired가 작아 ego에 바짝 붙고, 작으면 크게 벌린다.
        a_speed = self.accel_gain * (self.v_target - opp.v)
        if 0.0 < gap < self.gap_desired:     # 앞서 있지만 너무 가까움 → 살짝 가속해 떨어짐
            a_gap = 0.5 * (self.gap_desired - gap)
        elif gap <= 0.0:                     # 추월당함 → 따라붙기
            a_gap = 0.8 * min(-gap, 3.0)
        else:
            a_gap = 0.0
        a_cmd = a_speed + a_gap

        #* 횡방향: 선호 라인 + blocking (ego의 e_lat을 따라가 진로를 막음)
        e_target = (1.0 - self.block_gain) * self.lane_pref + self.block_gain * ego.e_lat

        #* No Noise — noise_std=0 이 기본. (>0으로 두면 예전처럼 궤적이 매번 흔들린다)
        if c.noise_std > 0.0:
            a_cmd += self.rng.normal(0.0, c.noise_std)
            e_target += self.rng.normal(0.0, c.noise_std * 0.5)
        return float(a_cmd), float(e_target)


#! 이름표 → 연속 좌표. 학습엔 안 쓰고 시각화/평가 편의용.
def personality_from_name(name: str) -> np.ndarray:
    if name not in PERSONALITY_PRESETS:
        raise KeyError(f"unknown preset '{name}'. choose from {list(PERSONALITY_PRESETS)}")
    return np.array(PERSONALITY_PRESETS[name], dtype=np.float32)


#! 연속 좌표 → 가장 가까운 이름표. 로그 찍을 때만 쓴다 (정보 손실 있음).
def nearest_preset_name(p: np.ndarray) -> str:
    p = np.asarray(p, dtype=np.float32)
    return min(PERSONALITY_PRESETS,
               key=lambda k: float(np.linalg.norm(p - np.array(PERSONALITY_PRESETS[k]))))

# ============================================================
# 4. Ego 정책 — Decision layer의 임시 stand-in
#    [5] Decision이 만들어지면 이 함수는 통째로 교체된다.
# ============================================================
def pick_candidate_placeholder(candidates, ego: VehicleState, opp: VehicleState, dt: float = 0.1):
    """
    아직 Prediction/Decision이 없으므로 '중앙선에 가깝고 앞차와 안 겹치는' 후보를 고르는
    최소 휴리스틱. 시각화에서 selected 궤적을 보여주기 위한 용도이고 학습과는 무관하다.
    return: (τ_selected, idx)  — 후보가 없으면 (None, None)
    """
    if not candidates:
        return None, None

    best, best_idx, best_cost = None, None, np.inf
    for i, τ in enumerate(candidates):
        T = len(τ)
        centerline_cost = float(np.mean(np.abs(τ[:, 1])))     # 중앙선 이탈
        progress_cost = -float(τ[-1, 0] - τ[0, 0])            # 전진량 (클수록 좋음)

        # 상대의 등속 예측과의 최소거리 (Prediction 모듈이 생기면 이 부분이 교체된다)
        opp_pred = np.stack([opp.s + opp.v * dt * np.arange(T),
                             np.full(T, opp.e_lat)], axis=1)
        d_min = float(np.min(np.linalg.norm(τ - opp_pred, axis=1)))
        collision_cost = 5.0 / max(d_min, 0.3)

        cost = 1.0 * centerline_cost + 0.5 * progress_cost + collision_cost
        if cost < best_cost:
            best, best_idx, best_cost = τ, i, cost
    return best, best_idx


# ============================================================
# 5. Env
# ============================================================
class RacingEnv:
    """
    최소 기능 환경. RL 학습용이 아니라 '모듈 파이프라인을 굴려보고 데이터를 쌓기' 위한 루프.

    step()이 반환하는 obs는 information.HistoryBuffer.push()가 요구하는 인자를 그대로 담는다:
        ego_state, opp_state, a_ego_prev, kappa
    """

    def __init__(self,
                 sim_cfg: Optional[SimConfig] = None,
                 track_cfg: Optional[TrackConfig] = None,
                 veh_cfg: Optional[VehicleConfig] = None,
                 opp_cfg: Optional[OppConfig] = None):
        self.cfg = sim_cfg or SimConfig()
        self.opp_cfg = opp_cfg or OppConfig()
        self.track = make_track(track_cfg or TrackConfig())
        vcfg = veh_cfg or VehicleConfig()
        self.ego = FrenetVehicle(vcfg, self.track)
        self.opp = FrenetVehicle(vcfg, self.track)
        self.rng = np.random.default_rng(self.cfg.seed)

        self.opp_policy: Optional[OpponentPolicy] = None
        self.opp_personality: Optional[np.ndarray] = None 
        self.opp_type: Optional[str] = None
        self.t = 0
        self.a_ego_prev = 0.0

    #!🌟 RESET — 이제 성향은 '3개 중 하나'가 아니라 [0,1]^2 연속 좌표다.
    #   opp_personality를 안 주면 U[0,1]^2 에서 새로 뽑는다 (= 매 에피소드 숨은 성향이 바뀜).
    #   opp_type(문자열)은 하위호환용: preset 좌표로 변환해서 넣어준다.
    def reset(self,
              opp_personality: Optional[np.ndarray] = None,
              opp_type: Optional[str] = None,
              seed: Optional[int] = None,
              opp_s0: Optional[float] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if opp_personality is not None:
            p = np.clip(np.asarray(opp_personality, dtype=np.float32), 0.0, 1.0)
        elif opp_type is not None:
            p = personality_from_name(opp_type)
        else:
            p = self.rng.uniform(0.0, 1.0, size=2).astype(np.float32)

        self.opp_personality = p
        self.opp_type = nearest_preset_name(p)          # 로그/시각화용 근사 이름표
        self.opp_policy = OpponentPolicy(self.opp_cfg, self.track, self.rng, personality=p)

        self.ego.reset(self.cfg.ego_s0, self.cfg.ego_v0)
        self.opp.reset(opp_s0 if opp_s0 is not None else self.cfg.opp_s0, self.cfg.opp_v0)
        self.t = 0
        self.a_ego_prev = 0.0
        return self._obs()

    #!🌟 STEP — ego 행동은 (a_cmd, e_lat_target). Decision layer가 생기면 거기서 넘어온다.
    def step(self, a_ego: float, e_lat_target_ego: float):
        dt = self.cfg.dt

        a_opp, e_opp = self.opp_policy.act(self.opp.state, self.ego.state)
        self.opp.step(a_opp, e_opp, dt)
        self.ego.step(a_ego, e_lat_target_ego, dt)

        self.a_ego_prev = self.ego.state.a
        self.t += 1

        info = {
            "opp_personality": self.opp_personality, 
            "opp_type": self.opp_type,
            "collision": self._check_collision(),
            "off_track": self.track.is_off_track(self.ego.state.e_lat),
            "gap": self.track.delta_s(self.ego.state.s, self.opp.state.s),
        }
        done = self.t >= self.cfg.max_steps or info["collision"]
        return self._obs(), done, info

    def _obs(self):
        kappa = self.track.lookahead_curvature(self.ego.state.s, self.cfg.lookahead_zeta)
        return {
            "ego_state": self.ego.state,
            "opp_state": self.opp.state,
            "a_ego_prev": self.a_ego_prev,
            "kappa": kappa,
        }

    def _check_collision(self) -> bool:
        ds = abs(self.track.delta_s(self.ego.state.s, self.opp.state.s))
        de = abs(self.ego.state.e_lat - self.opp.state.e_lat)
        return ds < self.cfg.collision_dist and de < self.cfg.collision_dist

    #! Inference의 recon target — decoder(Linear(belief_dim, 4))가 맞춰야 할 '상대의 다음 관측' 4차원.
    #  inference.py 주석에는 (x,y,θ,v)로 적혀 있지만 research_2는 Frenet이므로
    #  (Δs, e_lat_opp, v_opp, a_opp)로 정의한다.  ← inference.py 주석도 나중에 통일할 것
    def opp_next_obs(self) -> np.ndarray:
        return np.array([
            self.track.delta_s(self.ego.state.s, self.opp.state.s),
            self.opp.state.e_lat,
            self.opp.state.v,
            self.opp.state.a,
        ], dtype=np.float32)

    #! Prediction의 시작조건 — opp_next_obs()와 완전히 같은 4차원 스키마다.
    #  (같은 값이 "belief가 맞춰야 할 recon target"이자 "반응궤적 예측의 시작점"으로 두 번 쓰인다)
    def opp_ctx(self) -> np.ndarray:
        return self.opp_next_obs()
