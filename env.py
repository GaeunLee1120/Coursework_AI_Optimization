"""
env.py — research_2 전용 Frenet 레이싱 시뮬레이터

marl_research/env.py 의 OvalTrack / Vehicle / PersonalityConfig 구조를 참고하되,
research_2는 Generation~Decision이 전부 Frenet (s, e_lat) 공간에서 돌아가므로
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

from config import TrackConfig, VehicleConfig, OppConfig, SimConfig, PERSONALITIES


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
        #  n_laps_visual 바퀴치를 미리 만들어둬서 s가 누적돼도 그림이 끊기지 않게 한다.
        s_max = self.length * cfg.n_laps_visual
        s_grid = np.arange(0.0, s_max, cfg.centerline_ds)
        self.centerline = np.stack([s_grid, np.zeros_like(s_grid)], axis=1)  # (N, 2)

    #! 특정 s에서의 곡률 (s는 자동으로 wrap)
    def get_curvature(self, s: float) -> float:
        s = s % self.length
        if s < self._b1:
            return 0.0
        if s < self._b2:
            return self._kappa_curve
        if s < self._b3:
            return 0.0
        return self._kappa_curve

    #! HistoryBuffer에 들어가는 kappa — '지금'이 아니라 zeta[m] 앞의 곡률을 본다 (예견 정보)
    def lookahead_curvature(self, s: float, zeta: float = 5.0) -> float:
        return self.get_curvature(s + zeta)

    #! 트랙이 닫힌 루프이므로 Δs는 wrap 해서 [-L/2, L/2)로 계산
    def delta_s(self, s_from: float, s_to: float) -> float:
        d = (s_to - s_from) % self.length
        if d > self.length / 2:
            d -= self.length
        return d

    def is_off_track(self, e_lat: float) -> bool:
        return abs(e_lat) > self.half_width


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


class FrenetVehicle:
    """
    종방향: v += a*dt, s += v*dt  (a는 명령값을 그대로, 물리 한계로만 clip)
    횡방향: 목표 e_lat으로 1차 지연 추종 — 조향 대신 '횡속도 명령'으로 근사
    """

    def __init__(self, cfg: VehicleConfig, track: FrenetTrack):
        self.cfg = cfg
        self.track = track
        self.state = VehicleState()
        self.e_lat_target = 0.0

    def reset(self, s0: float, v0: float, e_lat0: float = 0.0):
        self.state = VehicleState(s=s0, e_lat=e_lat0, v=v0, a=0.0)
        self.e_lat_target = e_lat0

    #!🌟 STEP — a_cmd [m/s^2], e_lat_target [m]를 받아 dt만큼 전진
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
# 3. Opponent policy — 성향별 scripted 정책
#    ★ 이게 Inference가 추론해야 할 '숨은 타입'의 실체다.
#      같은 상황이라도 성향이 다르면 다른 궤적이 나와야 z_O가 성향 정보를 담게 된다.
# ============================================================
# class OpponentPolicy:
#     def __init__(self, cfg: OppConfig, track: FrenetTrack, rng: np.random.Generator):
#         self.cfg = cfg
#         self.track = track
#         self.rng = rng

#     def act(self, opp: VehicleState, ego: VehicleState) -> Tuple[float, float]:
#         """ return (a_cmd, e_lat_target) """
#         c = self.cfg
#         gap = self.track.delta_s(ego.s, opp.s)   # >0 이면 상대가 앞

#         #* 종방향: 목표속도 추종 + 원하는 간격(gap_desired) 유지
#         #  aggressive는 gap_desired가 작아 ego에 바짝 붙고, conservative는 크게 벌린다.
#         a_speed = c.accel_gain * (c.v_target - opp.v)
#         if 0.0 < gap < c.gap_desired:        # 앞서 있지만 너무 가까움 → 살짝 가속해 떨어짐
#             a_gap = 0.5 * (c.gap_desired - gap)
#         elif gap <= 0.0:                     # 추월당함 → 따라붙기
#             a_gap = 0.8 * min(-gap, 3.0)
#         else:
#             a_gap = 0.0
#         a_cmd = a_speed + a_gap

#         #* 횡방향: 선호 라인 + blocking (ego의 e_lat을 따라가 진로를 막음)
#         #  blocker는 block_gain이 커서 ego를 미러링하고, conservative는 0이라 중앙만 지킨다.
#         e_target = (1.0 - c.block_gain) * c.lane_pref + c.block_gain * ego.e_lat

#         #* 노이즈 — 같은 타입이라도 궤적이 매번 달라져야 belief가 '평균적 성향'을 학습한다
#         a_cmd += self.rng.normal(0.0, c.noise_std)
#         e_target += self.rng.normal(0.0, c.noise_std * 0.5)
#         return float(a_cmd), float(e_target)
class OpponentPolicy:
    """
    discrete 정책이 아닌, continuous personality vector를 받는 정책
    
    personality: (gap_desire_factor, block_gain_factor, ...) 형태
    - 각 factor는 [0, 1]로 정규화됨
    - gap_desire_factor=0 → 매우 공격적 (gap_desired 작음)
    - gap_desire_factor=1 → 매우 보수적 (gap_desired 큼)
    - block_gain_factor=0 → 블로킹 안 함
    - block_gain_factor=1 → 극도로 블로킹
    """
    
    def __init__(self, 
                 cfg: OppConfig, 
                 track: FrenetTrack, 
                 rng: np.random.Generator,
                 personality: np.ndarray = None):  # ← NEW
        self.cfg = cfg
        self.track = track
        self.rng = rng
        
        # personality ∈ ℝ^2 (최소한)
        if personality is None:
            personality = np.array([0.5, 0.5])  # neutral
        self.personality = np.clip(personality, 0.0, 1.0)
    
    def act(self, opp: VehicleState, ego: VehicleState) -> Tuple[float, float]:
        c = self.cfg
        gap = self.track.delta_s(ego.s, opp.s)
        
        # gap_desired를 personality에서 유도
        gap_des_min = 2.0   # 극도로 공격적
        gap_des_max = 10.0  # 극도로 보수적
        gap_desired = gap_des_min + self.personality[0] * (gap_des_max - gap_des_min)
        # personality[0]=0 → gap_desired=2.0 (aggressive)
        # personality[0]=1 → gap_desired=10.0 (conservative)
        
        # 종방향 동일
        a_speed = c.accel_gain * (c.v_target - opp.v)
        if 0.0 < gap < gap_desired:
            a_gap = 0.5 * (gap_desired - gap)
        elif gap <= 0.0:
            a_gap = 0.8 * min(-gap, 3.0)
        else:
            a_gap = 0.0
        a_cmd = a_speed + a_gap
        
        # block_gain도 personality에서 유도
        block_gain = self.personality[1]  # [0, 1] 직접 사용
        
        # 횡방향
        e_target = (1.0 - block_gain) * c.lane_pref + block_gain * ego.e_lat
        
        # 노이즈 (지금은 작게)
        a_cmd += self.rng.normal(0.0, c.noise_std)
        e_target += self.rng.normal(0.0, c.noise_std * 0.5)
        
        return float(a_cmd), float(e_target)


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
                 veh_cfg: Optional[VehicleConfig] = None):
        self.cfg = sim_cfg or SimConfig()
        self.track = FrenetTrack(track_cfg or TrackConfig())
        vcfg = veh_cfg or VehicleConfig()
        self.ego = FrenetVehicle(vcfg, self.track)
        self.opp = FrenetVehicle(vcfg, self.track)
        self.rng = np.random.default_rng(self.cfg.seed)

        self.opp_policy: Optional[OpponentPolicy] = None
        self.opp_type: Optional[str] = None
        self.t = 0
        self.a_ego_prev = 0.0

    # #!🌟 RESET — opp_type을 안 주면 3가지 성향 중 무작위 (= 매 에피소드 숨은 타입이 바뀜)
    # def reset(self, opp_type: Optional[str] = None, seed: Optional[int] = None):
    #     if seed is not None:
    #         self.rng = np.random.default_rng(seed)
    #     self.opp_type = opp_type or str(self.rng.choice(list(PERSONALITIES.keys())))
    #     self.opp_policy = OpponentPolicy(PERSONALITIES[self.opp_type], self.track, self.rng)

    #     self.ego.reset(self.cfg.ego_s0, self.cfg.ego_v0)
    #     self.opp.reset(self.cfg.opp_s0, self.cfg.opp_v0)
    #     self.t = 0
    #     self.a_ego_prev = 0.0
    #     return self._obs()
    def reset(self, opp_personality: Optional[np.ndarray] = None, seed: Optional[int] = None):
        """
        opp_personality: np.array([gap_factor, block_factor])  ∈ [0, 1]^2
        만약 None이면 무작위 샘플링
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        
        if opp_personality is None:
            # 무작위 샘플링 (3가지 discrete와는 달리, continuous 공간에서)
            opp_personality = self.rng.uniform(0.0, 1.0, size=2)
        
        self.opp_type = "continuous"  # discrete 대신 continuous로 표시
        self.opp_personality = opp_personality  # ← 저장 (Inference가 추론할 정보)
        
        self.opp_policy = OpponentPolicy(
            OppConfig(),  # 기본 config
            self.track,
            self.rng,
            personality=opp_personality  # ← NEW
        )
        
        self.ego.reset(self.cfg.ego_s0, self.cfg.ego_v0)
        self.opp.reset(self.cfg.opp_s0, self.cfg.opp_v0)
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
    # (Δs, e_lat_opp, v_opp, a_opp)
    def opp_next_obs(self) -> np.ndarray:
        return np.array([
            self.track.delta_s(self.ego.state.s, self.opp.state.s),
            self.opp.state.e_lat,
            self.opp.state.v,
            self.opp.state.a,
        ], dtype=np.float32)
