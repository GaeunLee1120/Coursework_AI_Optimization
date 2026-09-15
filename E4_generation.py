import numpy as np

from config import GenConfig
from utils.quintic import solve_quintic, evaluate_quintic

# [Generation] 5차 다항식 기반 Ego's 후보 궤적 생성 (Quintic Polynomial-based Candidate Trajectory Generation)

class Generation:
    def __init__(self, cfg: GenConfig):
        self.cfg = cfg

    #* Lattice Search 기반 후보 궤적 생성 (격자를 순회하며 candidates trajectory generation)
      # ego_state: ego의 현재 상태, opp_current_state: 상대의 현재 상태, track: 도로 track 정보
      # return: 후보 궤적 리스트 (각 궤적은 (T, 2) 배열, T=18)
    def generate(self, ego_state, opp_current_state, track):
        candidates = []
        dt = self.cfg.dt
        T = self.cfg.horizon * dt   #* quintic은 '초' 단위로 푼다 (state의 v[m/s], a[m/s^2]와 단위를 맞추기 위해)
        for d in self.cfg.lateral_offsets:  # [-1.5, -0.75, 0, 0.75, 1.5]
            for r in self.cfg.speed_ratios: # [0.9, 1.0, 1.1]
                v_target = ego_state.v * r
                # Longitudinal
                s_coeffs = solve_quintic(
                    (ego_state.s, ego_state.v, ego_state.a),
                    (ego_state.s + v_target*T, v_target, 0),
                    T
                )
                # Lateral
                e_coeffs = solve_quintic(
                    (ego_state.e_lat, 0, 0),
                    (d, 0, 0),
                    T
                )
                # 격자 조합으로 궤적 생성 (18개 시점, 종위치+횡위치 2개 값)
                τ = np.array([
                    [evaluate_quintic(s_coeffs, k*dt), evaluate_quintic(e_coeffs, k*dt)]
                    for k in range(self.cfg.horizon)
                ])

                if self._feasible(τ, track, opp_current_state):
                    candidates.append(τ)
        return candidates  # list of (T, 2) arrays, len <= 15


    #* 예외 처리 — 궤적이 track을 벗어나거나, 횡가속도가 너무 크거나, 상대와 충돌하거나,
    #  bicycle model의 최소회전반경보다 급하게 꺾이는 경우 제외
    def _feasible(self, τ, track, opp_state):
        # track 벗어남 체크
        if np.any(np.abs(τ[:,1]) > track.width/2):  # 모든 시점의 e_lat(횡위치)만 뽑아서 계산
            return False
        # 횡가속도 근사 체크
        lat_accel = np.diff(τ[:,1], n=2) / self.cfg.dt**2   # e_lat의 2차 차분 / dt^2 = 횡가속도 [m/s^2]
        if np.any(np.abs(lat_accel) > self.cfg.max_lateral_accel):
            return False
        # 첫번째 스텝(지금 이 순간) 명백한 충돌만 체크
        if np.linalg.norm(τ[0] - np.array([opp_state.s, opp_state.e_lat])) < 0.3:   # 0.3m
            return False
        # 최소회전반경 체크 — 이 궤적이 요구하는 곡률이 bicycle model의 최대 곡률(1/min_turn_radius)을 넘는지
        ds = np.diff(τ[:, 0])
        valid = ds > 1e-3  # s가 거의 안 변하는 구간은 heading 계산이 불안정해서 제외
        if np.count_nonzero(valid) > 1:
            heading = np.arctan2(np.diff(τ[:, 1])[valid], ds[valid])
            curvature = np.abs(np.diff(heading)) / np.maximum(ds[valid][1:], 1e-3)
            if np.any(curvature > 1.0 / self.cfg.min_turn_radius):
                return False
        return True