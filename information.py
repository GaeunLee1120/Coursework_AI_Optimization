import numpy as np
from collections import deque

from config import InfoConfig

# scene representation buffer (history buffer)

class HistoryBuffer:

    #! Input : ego_state, opp_state, a_ego_prev, kappa
    #! Output : H_t (M, 7) = [Δs, e_lat_opp, e_lat_ego, v_opp, v_ego, a_ego_prev, kappa] for t-M+1 ~ t
    #! Δs = s_opp - s_ego, e_lat_opp = opp_state.e_lat, e_lat_ego = ego_state.e_lat, v_opp 
    #! opp_state.v, v_ego = ego_state.v, a_ego_prev = a_ego_prev, kappa = kappa
    def push(self, ego_state, opp_state, a_ego_prev, kappa):
        row = [delta_s(ego_opp), opp.e_lat, ego.e_lat, opp.v, ego.v, a_prev, kappa]
        buffer.append(row) # maxlen = 10 (10steps)


    def get(self):
        return stack(buffer) # (10, 7)


