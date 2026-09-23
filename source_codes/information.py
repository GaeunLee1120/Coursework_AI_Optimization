import numpy as np
from collections import deque

from source_codes.config import InfoConfig
from source_codes.env import delta_s

# ============================================================
# E1. 정보 -- scene representation buffer (history buffer)
# ------------------------------------------------------------
# Goal  : 과거 M스텝의 EV-OV 상호작용을 한 장의 행렬로 모아 encoder(E2)에 넘긴다
# Input : ego_state, opp_state (pytypes.VehicleState), a_ego_prev, kappa(3,)
# Output: H_t (M, 9)
#
# H_t 한 행의 9개 feature:
#   0  Δs          = s_opp - s_ego   (>0 이면 상대가 앞).  상호작용의 핵심 변수
#   1  e_lat_opp   = 상대의 횡위치.   blocking 행동이 여기서 드러난다
#   2  e_lat_ego   = ego의 횡위치.    상대의 blocking은 이 값을 따라온다
#   3  v_opp       = 상대 종방향 속도
#   4  v_ego       = ego 종방향 속도
#   5  a_ego_prev  = 직전 ego 가속 명령. 상대 반응의 원인을 설명
#   6  kappa0      = 상대 위치의 곡률          (전방 0.0 m)
#   7  kappa1      = 전방 0.5 m 지점의 곡률 (추가된 값)
#   8  kappa2      = 전방 1.0 m 지점의 곡률 (추가된 값)
#
# !! kappa를 3개 쓰는 이유
#    곡률 1개는 "지금 코너인가"만 알려주고 "코너에 진입하는 중인가"를 모른다.
#    3개면 기울기가 생겨 h_t(주행 맥락)가 진입/탈출을 구분할 수 있다.
#    pytypes.TrackLookahead의 기본값이 l=1.5m, dl=0.5m -> n=3 이라
#    track.update_curvature()가 공짜로 채워준다.
#
# !! 이 feature들은 encoder의 입력일 뿐, 어느 것도 z_O/h_t의 "정답"이 아니다.
#    z_O의 의미는 목적함수(aux MSE + MDN NLL)가 만든다.
# ============================================================


class HistoryBuffer:

    def __init__(self, cfg: InfoConfig, track):
        """
        cfg.M     : 버퍼 길이 [스텝] (=10, 1.0초 분량)
        cfg.z_dim : 한 행의 차원 (=9)
        track     : Δs의 랩 wrap 처리에 필요
        """
        self.cfg = cfg
        self.track = track
        self.buffer = deque(maxlen=cfg.M)

    def push(self, ego_state, opp_state, a_ego_prev: float, kappa) -> None:
        """
        한 스텝의 관측을 버퍼에 넣는다. RacingEnv.observe()의 반환을 그대로 받는다.
        maxlen이 M이므로 M개를 넘으면 가장 오래된 행이 자동으로 밀려난다.
        """
        k = np.asarray(kappa, dtype=float).ravel()
        row = [
            delta_s(self.track, ego_state.p.s, opp_state.p.s),   # 0  Δs
            opp_state.p.x_tran,                                   # 1  e_lat_opp
            ego_state.p.x_tran,                                   # 2  e_lat_ego
            opp_state.v.v_long,                                   # 3  v_opp
            ego_state.v.v_long,                                   # 4  v_ego
            float(a_ego_prev),                                    # 5  a_ego_prev
            k[0], k[1], k[2],                                     # 6~8 kappa lookahead
        ]
        # Append headings for the 4D predictor; preserve the original 9-feature API.
        if self.cfg.z_dim == 11:
            row += [opp_state.p.e_psi, ego_state.p.e_psi]
        assert len(row) == self.cfg.z_dim, f"z_dim 불일치: {len(row)} != {self.cfg.z_dim}"
        self.buffer.append(row)

    def is_ready(self) -> bool:
        """버퍼가 M개로 꽉 찼는지. 샘플을 뜨기 전에 반드시 확인해야 한다."""
        return len(self.buffer) == self.cfg.M

    def get(self) -> np.ndarray:
        """(M, z_dim) 배열. E2 Representation의 입력."""
        return np.stack(self.buffer, axis=0)

    def reset(self) -> None:
        self.buffer.clear()
