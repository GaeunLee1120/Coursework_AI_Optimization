import torch

from config import InfoConfig, RepConfig, InferConfig, GenConfig
from information import HistoryBuffer
from representation import Representation
from inference import Inference
from generation import Generation


class FrameworkV0Partial:
    # Whole Flow Code
    """ Info -> Rep -> Inference / Generation (fork 구조) """
    def __init__(self):
        self.history = HistoryBuffer(InfoConfig())
        self.rep = Representation(RepConfig())
        self.infer = Inference(InferConfig())
        self.gen = Generation(GenConfig())

    def step(self, ego_state, opp_state, track, a_ego_prev, kappa):
        self.history.push(ego_state, opp_state, a_ego_prev, kappa)
        H_t = torch.tensor(self.history.get_H(), dtype=torch.float32).unsqueeze(0)

        h_t, z_O = self.rep(H_t)                      # [2]
        belief = self.infer(z_O)                        # [3] — Generation과 독립 (fork)
        candidates = self.gen.generate(ego_state, opp_state, track)  # [4] — belief 안 씀

        return h_t, belief, candidates
        # 다음 단계(Prediction)가 belief + candidates + h_t를 받아 합류
