import numpy as np
from collections import deque

from config import InfoConfig

# scene representation buffer (history buffer)
# Input : ego_state, opp_state, a_ego_prev, kappa
# Output : H_t (M, 7) = [Δs, e_lat_opp, e_lat_ego, v_opp, v_ego, a_ego_prev, kappa] for t-M+1 ~ t

class HistoryBuffer:

    # 이 객체가 데이터를 담을 그릇을 만듦.
    def __init__(self, cfg: InfoConfig, track):
        self.track = track
        self.buffer = deque(maxlen=cfg.M)

    
    # Δs = s_opp - s_ego, e_lat_opp = opp_state.e_lat, e_lat_ego = ego_state.e_lat, v_opp
    # opp_state.v, v_ego = ego_state.v, a_ego_prev = a_ego_prev, kappa = kappa
    def push(self, ego_state, opp_state, a_ego_prev, kappa):
        row = [
            self.track.delta_s(ego_state.s, opp_state.s),
            opp_state.e_lat,
            ego_state.e_lat,
            opp_state.v,
            ego_state.v,
            a_ego_prev,
            kappa,
        ]
        self.buffer.append(row) # maxlen = 10 (10steps)


    def get(self):
        return np.stack(self.buffer, axis=0) # (10, 7)


