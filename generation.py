import numpy as np
from utils.quintic import solve_quintic, evaluate_quintic

class Generation:
    def __init__(self, cfg: GenConfig):
        self.cfg = cfg

    def generate(self, ego_state, opp_current_state, track):
        candidates = []
        for d in self.cfg.lateral_offsets:
            for r in self.cfg.speed_ratios:
                v_target = ego_state.v * r
                s_coeffs = solve_quintic(
                    (ego_state.s, ego_state.v, ego_state.a),
                    (ego_state.s + v_target*self.cfg.horizon*0.1, v_target, 0),
                    self.cfg.horizon
                )
                e_coeffs = solve_quintic(
                    (ego_state.e_lat, 0, 0),
                    (d, 0, 0),
                    self.cfg.horizon
                )
                τ = np.array([
                    [evaluate_quintic(s_coeffs, t), evaluate_quintic(e_coeffs, t)]
                    for t in range(self.cfg.horizon)
                ])
                if self._feasible(τ, track, opp_current_state):
                    candidates.append(τ)
        return candidates  # list of (T, 2) arrays, len <= 15

    def _feasible(self, τ, track, opp_state):
        if np.any(np.abs(τ[:,1]) > track.width/2):
            return False
        # 횡가속도 근사 체크
        lat_accel = np.diff(τ[:,1], n=2)
        if np.any(np.abs(lat_accel) > self.cfg.max_lateral_accel * 0.01):  # dt^2 스케일
            return False
        # 초반 스텝 명백한 충돌만
        if np.linalg.norm(τ[0] - np.array([opp_state.s, opp_state.e_lat])) < 0.3:
            return False
        return True