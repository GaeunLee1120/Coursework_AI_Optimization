import torch

from config import InfoConfig, RepConfig, InferConfig, GenConfig, PredConfig
from information import HistoryBuffer
from representation import Representation
from inference import Inference
from generation import Generation
from prediction import Prediction


class FrameworkV0:
    # Whole Flow Code
    """ Info -> Rep -> (Inference | Generation) -> Prediction """
    def __init__(self, pred_cfg: PredConfig = None, infer_cfg: InferConfig = None):
        infer_cfg = infer_cfg or InferConfig()
        self.history = HistoryBuffer(InfoConfig())
        self.rep = Representation(RepConfig())
        self.infer = Inference(infer_cfg)
        self.gen = Generation(GenConfig())
        self.pred = Prediction(pred_cfg or PredConfig(), belief_dim=infer_cfg.belief_dim)

    def step(self, ego_state, opp_state, track, a_ego_prev, kappa, with_prediction=True):
        """
        return h_t, belief, candidates, opp_pred
          opp_pred : (J, K, T, 2) 절대좌표 — with_prediction=False면 None
        """
        self.history.push(ego_state, opp_state, a_ego_prev, kappa)
        H_t = torch.tensor(self.history.get_H(), dtype=torch.float32).unsqueeze(0)

        h_t, z_O = self.rep(H_t)                                     # [2] Representation
        belief = self.infer(z_O)                                     # [3] Inference — Generation과 독립(fork)
        candidates = self.gen.generate(ego_state, opp_state, track)  # [4] Generation — belief 안 씀

        opp_pred = None
        if with_prediction:
            #* [5] Prediction — 여기서 belief(무엇을 믿는가) + candidates(내가 뭘 할 건가)가 합류한다
            opp_pred = self.pred.predict(belief, candidates, ego_state, opp_state)

        return h_t, belief, candidates, opp_pred

    # --- 체크포인트 편의 함수 -------------------------------------------------
    def state_dict(self):
        return {"rep": self.rep.state_dict(),
                "infer": self.infer.state_dict(),
                "pred": self.pred.state_dict()}

    def load_state_dict(self, sd, strict=True):
        self.rep.load_state_dict(sd["rep"], strict=strict)
        self.infer.load_state_dict(sd["infer"], strict=strict)
        if "pred" in sd:
            self.pred.load_state_dict(sd["pred"], strict=strict)

    def eval(self):
        self.rep.eval(); self.infer.eval(); self.pred.eval()
        return self


#! 하위호환 별칭 — 예전 이름으로 import하던 코드가 깨지지 않게
FrameworkV0Partial = FrameworkV0