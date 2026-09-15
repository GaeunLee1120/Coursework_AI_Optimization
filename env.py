"""
env.py — Frenet 레이싱 시뮬레이터 (scripted opponent 검증용)

Components
----------
FrenetTrack / StraightTrack – s 기반 곡률 조회, 시각화용 centerline, Δs wrap
VehicleState    – (s, e_lat, v, a) — information/generation/visualization이 모두 쓰는 상태
FrenetVehicle   – 종방향 적분 + 횡방향 1차 지연 추종
OpponentPolicy  – discrete 성향(aggressive/conservative/neutral)별 scripted 정책
                  ← Inference의 학습 신호(정답 라벨) 원천. self-play로 바뀌기 전까지의 검증용.
RacingEnv       – reset/step + HistoryBuffer 입력에 필요한 값(kappa, a_ego_prev) 제공
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from config import TrackConfig, VehicleConfig, OppConfig, SimConfig


# ============================================================
# 1. Track — Frenet 전용, 직선 트랙 등 여러 트랙모양 정의
# ============================================================
class FrenetTrack:
class StraightTrack:
 


# ============================================================
# 2. Vehicle — bicyle model 적용
# ============================================================
@dataclass
class VehicleState:
    s: float = 0.0        # 종방향 위치 [m] (누적, wrap 안 함)
    e_lat: float = 0.0    # 횡방향 위치 [m] (>0 왼쪽)
    v: float = 0.0        # 종방향 속도 [m/s]
    a: float = 0.0        # 종방향 가속도 [m/s^2]
    psi_err: float = 0.0  # 트랙 접선 대비 heading 오차 [rad] — bicycle model에 필요한 상태

# ============================================================
# 3. Controller 
# ============================================================
# 목표 e_lat -> 조향각(delta) 변환 (Pure Pursuit). ego/opponent 둘 다 이 저수준 컨트롤러를 씀.
def pure_pursuit_steer(state: VehicleState, e_lat_target: float, cfg: VehicleConfig, half_width: float) -> float:
    e_lat_target = float(np.clip(e_lat_target, -half_width, half_width))
    alpha = math.atan2(e_lat_target - state.e_lat, cfg.lookahead) - state.psi_err
    delta = math.atan2(2.0 * cfg.wheelbase * math.sin(alpha), cfg.lookahead)
    return float(np.clip(delta, -cfg.max_steer, cfg.max_steer))

# ============================================================
# 4. Vehicle - bicyle model
# ============================================================
class FrenetVehicle:
    """
    Frenet kinematic bicycle model (Ackermann steering):
        s_dot   = v*cos(psi_err) / (1 - e_lat*kappa(s))
        e_lat_dot = v*sin(psi_err)
        psi_err_dot = (v/L)*tan(delta) - kappa(s)*s_dot
        v_dot   = a
    step()은 (a_cmd, e_lat_target)을 받아 내부에서 Pure Pursuit로 delta를 계산한다
    (호출부인 OpponentPolicy/data_collection은 e_lat_target 인터페이스를 그대로 씀).
    """


# ============================================================
# 3. Opponent policy — discrete 성향(aggressive/conservative/neutral) scripted 정책
#    Inference가 추론해야 할 '숨은 타입'
#    self-play로 넘어가기 전까지, "타입 → 행동"이 검증 가능한(정답이 있는) 고정 규칙
# ============================================================
class OpponentPolicy:
    def __init__(self, cfg: OppConfig, track, rng: np.random.Generator, type_idx: int):
        self.cfg = cfg
        self.track = track
        self.rng = rng
        self.type_idx = type_idx
        self.type_name = cfg.types[type_idx]

        self.gap_desired = cfg.gap_desired[type_idx]
        self.v_target = cfg.v_target[type_idx]
        self.accel_gain = cfg.accel_gain[type_idx]
        self.block_gain = cfg.block_gain[type_idx]
        self.lane_pref = cfg.lane_pref

    def act(self, opp: VehicleState, ego: VehicleState) -> Tuple[float, float]:
        """ return (a_cmd, e_lat_target) """
        c = self.cfg
        gap = self.track.delta_s(ego.s, opp.s)   # >0 이면 상대가 앞

        # 종방향: 목표속도 추종 + 원하는 간격(gap_desired) 유지
        a_speed = self.accel_gain * (self.v_target - opp.v)
        if 0.0 < gap < self.gap_desired:
            a_gap = 0.5 * (self.gap_desired - gap)
        elif gap <= 0.0:
            a_gap = 0.8 * min(-gap, 3.0)
        else:
            a_gap = 0.0
        a_cmd = a_speed + a_gap

        # 횡방향: 선호 라인 + blocking (ego의 e_lat을 따라가 진로를 막음)
        e_target = (1.0 - self.block_gain) * self.lane_pref + self.block_gain * ego.e_lat

        if c.noise_std > 0.0:
            a_cmd += self.rng.normal(0.0, c.noise_std)
            e_target += self.rng.normal(0.0, c.noise_std * 0.5)
        return float(a_cmd), float(e_target)


# ============================================================
# 4. Ego 정책 — Decision layer의 임시 stand-in
#    Decision이 만들어지면 이 함수는 통째로 교체된다.
# ============================================================
def pick_candidate_placeholder(candidates, ego: VehicleState, opp: VehicleState, dt: float = 0.1):
    """
    '중앙선에 가깝고, 진행량이 크고, 상대 등속 예측과 안 겹치는' 후보를 고르는 최소 휴리스틱.
    return: (τ_selected, idx) — 후보가 없으면 (None, None)
    """



# ============================================================
# 5. Env
# ============================================================
class RacingEnv:
    """
    최소 기능 환경 — '모듈 파이프라인을 굴려보고 데이터를 쌓기' 위한 루프.
    step()이 반환하는 obs는 HistoryBuffer.push()가 요구하는 인자를 그대로 담는다:
        ego_state, opp_state, a_ego_prev, kappa
    """
