import numpy as np
from collections import deque

from config import InfoConfig

# window size M, state dimension 7
# scene representation H_t: (M, 7) = (Δs, e_lat_opp, e_lat_ego, v_opp, v_ego, a_ego_prev, kappa)
# H_t is used for Representation (GRU) to get h_t and z_O & (10,7)
# [information type] past + current (ego_state, opp_state, a_ego_prev, kappa) are stored in HistoryBuffer
# [coordination] scene-centric representation (ego_state is origin) is used for learning independent representation (now)

class HistoryBuffer:
    #* track: FrenetTrack — delta_s를 wrap 처리해서 계산하는 데 필요 (oval이라 s가 누적되며 랩을 돎)
    def __init__(self, cfg: InfoConfig, track):
        self.M = cfg.M
        self.buffer = deque(maxlen=cfg.M)
        self.track = track

    def push(self, ego_state, opp_state, a_ego_prev, kappa):
        z_t = np.array([
            self.track.delta_s(ego_state.s, opp_state.s),  # Δs, 상대가 앞이면 양수
            opp_state.e_lat,    # e_lat_opp
            ego_state.e_lat,    # e_lat_ego
            opp_state.v,        # v_opp
            ego_state.v,        # v_ego
            a_ego_prev,         # a_ego_prev
            kappa,               # kappa

        ])
        self.buffer.append(z_t)

    def get(self):
        # 부족하면 0-padding (에피소드 초반)
        H = np.zeros((self.M, 7))
        recent = list(self.buffer)
        if recent:   #* 비어 있으면 H[-0:] 가 배열 전체를 가리켜 broadcast 에러가 남
            H[-len(recent):] = recent
        return H  # (M, 7), 시간순(과거→현재)

    def reset(self):
        self.buffer.clear()