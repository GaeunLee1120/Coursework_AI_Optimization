import numpy as np

from source_codes.config import GenConfig
from source_codes.utils.quintic import solve_quintic, evaluate_quintic

# ============================================================
# E4. 생성 -- ego 후보 궤적 (5차 다항식 lattice)
# ------------------------------------------------------------
# Goal  : 현재 ego 상태에서 출발하는 주행 가능 후보 궤적 5개를 만든다
# Input : ego_state, opp_state (pytypes.VehicleState), track
# Output: 후보 리스트. 각 후보는 (T, 2) = [s, e_lat] x T스텝
#
# 후보 5개 = lateral_offsets 5개 x speed_ratios 1개.
#   종방향 자유도를 접은 이유: 이 연구의 핵심 상호작용이 "상대가 lateral
#   distance를 줄여 진로를 막는다"는 횡방향 서사이므로 횡방향을 남긴다.
#
# !! generate_all()을 쓸 것: 고정 길이 5개 + feasibility mask를 함께 반환한다.
#    E8(RL)의 action space는 고정 크기(5)여야 하는데 feasibility 필터가 개수를
#    줄이므로, infeasible 후보의 logit을 -inf로 마스킹해야 한다. 그 마스크가
#    없으면 존재하지 않는 후보를 고르거나 확률분포가 왜곡된다.
# ============================================================


class Generation:
    def __init__(self, cfg: GenConfig):
        self.cfg = cfg

    # --------------------------------------------------------
    def _build(self, ego_state, d: float, r: float) -> np.ndarray:
        """
        하나의 (횡방향 목표 d, 속도 배율 r) 조합에 대해 quintic 궤적을 만든다.

        quintic(5차 다항식)을 쓰는 이유: 시작/끝의 위치·속도·가속도 6개 조건을
        모두 만족시키려면 계수가 6개 필요하다 -> 5차.
        시간 단위는 '초'로 푼다 (state의 v[m/s], a[m/s^2]와 단위를 맞추기 위해).
        """
        dt, T_steps = self.cfg.dt, self.cfg.horizon
        T = T_steps * dt

        v_now = ego_state.v.v_long
        a_now = ego_state.u.u_a            # 직전 가속 명령을 현재 가속으로 사용
        v_target = v_now * r

        # 종방향: (s, v, a) -> (s + v_t*T, v_t, 0)
        s_coeffs = solve_quintic((ego_state.p.s, v_now, a_now),
                                 (ego_state.p.s + v_target * T, v_target, 0.0), T)
        # 횡방향: (e_lat, 0, 0) -> (d, 0, 0)
        e_coeffs = solve_quintic((ego_state.p.x_tran, 0.0, 0.0), (d, 0.0, 0.0), T)

        return np.array([[evaluate_quintic(s_coeffs, k * dt),
                          evaluate_quintic(e_coeffs, k * dt)]
                         for k in range(T_steps)])

    # --------------------------------------------------------
    def generate_all(self, ego_state, opp_state, track) -> dict:
        """
        고정 길이 후보 5개와 feasibility mask를 함께 반환한다. (E8용)

        returns dict:
          candidates : list[np.ndarray (T,2)]  길이 = cfg.n_candidates (항상 5)
          mask       : list[bool]              True면 주행 가능
        """
        cands, mask = [], []
        for d in self.cfg.lateral_offsets:
            for r in self.cfg.speed_ratios:
                tau = self._build(ego_state, d, r)
                cands.append(tau)
                mask.append(self._feasible(tau, opp_state, track))
        return dict(candidates=cands, mask=mask)

    def generate(self, ego_state, opp_state, track) -> list:
        """feasible 후보만 담은 가변 길이 리스트. (마스킹이 필요없는 곳에서만)"""
        out = self.generate_all(ego_state, opp_state, track)
        return [c for c, m in zip(out["candidates"], out["mask"]) if m]

    # --------------------------------------------------------
    def _feasible(self, tau: np.ndarray, opp_state, track) -> bool:
        """
        네 가지 물리/안전 조건을 검사한다. 하나라도 위반하면 False.
          1) 트랙 폭 이탈
          2) 횡가속도 한계 초과
          3) 첫 스텝에서의 명백한 충돌
          4) bicycle model의 최소 회전반경보다 급한 곡률 요구
        """
        half_w = track.track_width / 2.0

        # 1) 트랙 이탈 -- 모든 시점의 e_lat 검사
        if np.any(np.abs(tau[:, 1]) > half_w):
            return False

        # 2) 횡가속도 근사 = e_lat의 2차 차분 / dt^2  [m/s^2]
        lat_accel = np.diff(tau[:, 1], n=2) / self.cfg.dt ** 2
        if np.any(np.abs(lat_accel) > self.cfg.max_lateral_accel):
            return False

        # 3) 지금 이 순간의 명백한 충돌만 (미래 충돌은 예측기/Decision의 일)
        if np.hypot(tau[0, 0] - opp_state.p.s, tau[0, 1] - opp_state.p.x_tran) < 0.3:
            return False

        # 4) 최소 회전반경 -- 궤적이 요구하는 곡률이 1/min_turn_radius를 넘는지
        ds = np.diff(tau[:, 0])
        valid = ds > 1e-3          # s가 거의 안 변하는 구간은 heading 계산이 불안정
        if np.count_nonzero(valid) > 1:
            heading = np.arctan2(np.diff(tau[:, 1])[valid], ds[valid])
            curvature = np.abs(np.diff(heading)) / np.maximum(ds[valid][1:], 1e-3)
            if np.any(curvature > 1.0 / self.cfg.min_turn_radius):
                return False

        return True
