"""
Training MDN Model (Pretrained) and Execute prediction through pretrained model
차량의 조향, 가속을 직접 제어하지는 않음.
Backpropagation & Weight Update (한번 어떻게 학습할지)
한 배치를 받아 Representation -> MDN -> NLL을 계산하고 
backward()와 optimzer.step()으로 가중치를 업데이트함.

"""

# 5개 후보의 예측 중 실행한 후보 하나를 골라 정답과 비교한다.
# train_step()은 역전파, 가중치 업데이트를 하고
# validate_step()은 점수만 계산한다.


from dataclasses import asdict
from typing import Tuple

import torch
from torch import Tensor
from torch import nn

from barcgp.prediction.mdn_distributions import (
    constrain_parameters,
    trajectory_mixture_nll,
)
from barcgp.prediction.mdn_models import CandidateConditionedMDN, MDNModelConfig

# 학습용, 실제 실행한 ego 후보의 출력만 골라 정답 궤적과 비교함.
# Train Step은 가중치를 업데이트, validate step은 loss만 확인, save model은 학습 상태 저장
class MDNController:
    def __init__(
        self,
        representation: nn.Module,
        model: CandidateConditionedMDN,
        config: MDNModelConfig,
        learning_rate: float = 1e-3,
    ):
        self.representation = representation
        self.model = model
        self.config = config
        self.optimizer = torch.optim.Adam(
            list(representation.parameters()) + list(model.parameters()),
            lr=learning_rate,
        )

    # 후보별 출력 중, 실행한 ego 후보를 골라서 trajectory NLL 계산
    def _loss(
        self,
        history: Tensor,
        ego_candidates: Tensor,
        opponent_current: Tensor,
        opponent_future: Tensor,
        executed_candidate_idx: Tensor,
        valid_mask: Tensor,
    ) -> Tensor:
        h_t, z_o = self.representation(history)
        output = self.model(h_t, z_o, ego_candidates, opponent_current)
        rows = torch.arange(opponent_future.shape[0], device=opponent_future.device)
        candidate = executed_candidate_idx.long()
        return trajectory_mixture_nll(
            opponent_future,
            output.mean[rows, candidate],
            output.raw_scales[rows, candidate],
            output.mode_logits[rows, candidate],
            valid_mask,
        )

    # 한 배치의 Loss 계산 -> 역전파 -> 가중치 업데이트
    def train_step(
        self,
        history: Tensor,
        ego_candidates: Tensor,
        opponent_current: Tensor,
        opponent_future: Tensor,
        executed_candidate_idx: Tensor,
        valid_mask: Tensor,
    ) -> float:
        self.representation.train()
        self.model.train()
        self.optimizer.zero_grad()
        loss = self._loss(
            history, ego_candidates, opponent_current,
            opponent_future, executed_candidate_idx, valid_mask,
        )
        loss.backward()
        self.optimizer.step()
        return loss.item()

    # 가중치를 바꾸지 않고 한 배치의 Loss 확인
    @torch.no_grad()
    def validate_step(
        self,
        history: Tensor,
        ego_candidates: Tensor,
        opponent_current: Tensor,
        opponent_future: Tensor,
        executed_candidate_idx: Tensor,
        valid_mask: Tensor,
    ) -> float:
        self.representation.eval()
        self.model.eval()
        loss = self._loss(
            history, ego_candidates, opponent_current,
            opponent_future, executed_candidate_idx, valid_mask,
        )
        return loss.item()

    # MDN 상태 저장, Weight, optimzer state 저장
    def save_model(self, path: str) -> None:
        with open(path, "wb") as file:
            torch.save({
                "config": asdict(self.config),
                "representation_config": vars(self.representation.cfg).copy(),
                "representation_input_dim": self.representation.z_dim,
                "representation_state_dict": self.representation.state_dict(),
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            }, file)


########################################################################################


# 추론용, 저장된 가중치를 불러옴. (실제 deployment때 씀)
# Prediction modes는 새 입력에 대해 후보별 모드 확률, 미래 위치 평균, 표준편차를 계산해서 반환
class MDNControllerTrained:
    def __init__(self, checkpoint_path: str, representation: nn.Module,
                 device: str = "cpu"):
        self.device = torch.device(device)
        with open(checkpoint_path, "rb") as file:
            checkpoint = torch.load(file, map_location=self.device, weights_only=True)
        config = MDNModelConfig(**checkpoint["config"])
        self.representation = representation.to(self.device)
        self.representation.load_state_dict(checkpoint["representation_state_dict"])
        self.representation.eval()
        self.model = CandidateConditionedMDN(config).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    # 저장된 chkpoint를 읽고 후보별 모드 확률, 평균 scale 반환
    @torch.inference_mode()
    def predict_modes(
        self,
        history: Tensor,
        ego_candidates: Tensor,
        opponent_current: Tensor,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        h_t, z_o = self.representation(history.to(self.device))
        output = self.model(
            h_t,
            z_o,
            ego_candidates.to(self.device),
            opponent_current.to(self.device),
        )
        probabilities = torch.softmax(output.mode_logits, dim=-1)
        scales = constrain_parameters(output.raw_scales)
        return probabilities, output.mean, scales
