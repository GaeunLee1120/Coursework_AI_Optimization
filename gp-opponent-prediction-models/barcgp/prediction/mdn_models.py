"""
Opponent Prediction Using MDN Decoder
Additionaly, when Ego trajectory encodes feature through Flatten + MLP

+ Encoder may be replaced

1. Why Flatten + MLP?
Just simple.

"""

from __future__ import annotations
from dataclasses import dataclass
from typing import NamedTuple

import torch
from torch import Tensor
import torch.nn as nn


class MDNOutput(NamedTuple):
    """Raw outputs for every ego candidate and opponent trajectory mode.

    Attributes:
        mode_logits: ``[B, C, K]`` trajectory-mode logits.
        mean: ``[B, C, K, H, 2]`` Frenet (s, x_tran) means.
        raw_scales: ``[B, C, K, H, 2]`` unconstrained scales for s and x_tran.
    """

    mode_logits: Tensor
    mean: Tensor
    raw_scales: Tensor

# H = 후보 궤적에 들어 있는 시간 지점 수 (horizon)
# D = 각 지점에서 Encoder에 넣는 숫자 수

@dataclass(frozen=True)
class MDNModelConfig:
    """Dimensions needed to connect the candidate encoder and MDN."""

    h_dim: int
    z_o_dim: int
    horizon: int
    num_modes: int = 3
    candidate_dim: int = 2
    opponent_dim: int = 2
    state_dim: int = 2
    candidate_hidden_dim: int = 64
    context_hidden_dim: int = 128

    def __post_init__(self) -> None:
        integer_fields = (
            "h_dim",
            "z_o_dim",
            "horizon",
            "num_modes",
            "candidate_dim",
            "opponent_dim",
            "state_dim",
            "candidate_hidden_dim",
            "context_hidden_dim",
        )
        for name in integer_fields:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

        if self.state_dim != 2:
            raise ValueError(
                "The initial MDN predicts a bivariate Frenet state "
                "(s, x_tran), so state_dim must be 2"
            )

#! Ego 미래 후보 궤적을 Feature로 만들기 위함 (MDN에 넣기 위해)
# https://docs.pytorch.org/tutorials/beginner/basics/buildmodel_tutorial.html
class CandidateEncoder(nn.Module):
    """Encode each ego candidate sequence with Flatten+MLP.

    Input:
        ego_candidates: ``[B, C, H, D_ego]``.
    Output:
        candidate_embeddings: ``[B, C, E]``.
    """

    # 학습할 층 만들기
    def __init__(self, horizon, candidate_dim, embedding_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(start_dim=2),
            nn.Linear(horizon * candidate_dim, 64),
            nn.ReLU(),
            nn.Linear(64, embedding_dim),
        )

    # 입력이 위 층을 통과하게 함
    def forward(self, ego_candidates: Tensor):
        # [B, C, H, D] → [B, C, embedding_dim]
        return self.encoder(ego_candidates)
       
#! Based on Tony Duan's MDN stack; adapted to trajectory-level 2D modes.
class MixtureDensityNetwork(nn.Module):
    """
    Predict K opponent trajectory modes from each candidate's features.
    Input x : [B, C, dim_in]
    Output : MDN Output with K full trajectories of H future Frenet positions (s, x_tran) per ego candidate.
    """

    # 층 구성하는 함수
    def __init__(self, dim_in: int, dim_out: int, n_components: int,
                 hidden_dim: int, horizon: int):
        super().__init__()
        if dim_out != 2:
            raise ValueError("dim_out must be 2 for (s, x_tran)")
        self.dim_out = dim_out
        self.n_components = n_components
        self.horizon = horizon

        # 확률을 계산한 pi_network
        self.pi_network = nn.Sequential(
            nn.Linear(dim_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_components),
        )

        # 궤적 파라미터를 만드는 normal_network
        self.normal_network = nn.Sequential(
            nn.Linear(dim_in, hidden_dim),
            nn.ReLU(),
            # Each step has 2 means and 2 raw scales.
            nn.Linear(hidden_dim, n_components * horizon * 4),
        )

    # 층을 통과하게 하는 함수
    def forward(self, x: Tensor) -> MDNOutput:
        """Return raw parameters for [B, C, dim_in] input."""
        batch, candidates, _ = x.shape
        mode_logits = self.pi_network(x)  # [B, C, K]
        params = self.normal_network(x).reshape(
            batch, candidates, self.n_components, self.horizon, 4
        )
        mean = params[..., :2]
        raw_scales = params[..., 2:4]
        return MDNOutput(mode_logits, mean, raw_scales)

#! 최종적으로 우리가 구현하고자 하는 Predictor 
class CandidateConditionedMDN(nn.Module):
    """Combine shared interaction context with each ego candidate.

    h_t: [B, h_dim], z_o: [B, z_o_dim],
    ego_candidates: [B, C, H, candidate_dim],
    opponent_current: [B, opponent_dim].
    Returns an MDNOutput containing C candidate-conditioned mixtures.
    """

    def __init__(self, config: MDNModelConfig):
        super().__init__()
        self.candidate_encoder = CandidateEncoder(
            config.horizon, config.candidate_dim, config.candidate_hidden_dim
        )
        input_dim = (
            config.h_dim + config.z_o_dim
            + config.candidate_hidden_dim + config.opponent_dim
        )
        self.mdn = MixtureDensityNetwork(
            dim_in=input_dim,
            dim_out=config.state_dim,
            n_components=config.num_modes,
            hidden_dim=config.context_hidden_dim,
            horizon=config.horizon,
        )

    def forward(
        self,
        h_t: Tensor,
        z_o: Tensor,
        ego_candidates: Tensor,
        opponent_current: Tensor,
    ) -> MDNOutput:
        """Predict opponent trajectories for each candidate [B, C, H, D]."""
        candidate_features = self.candidate_encoder(ego_candidates)
        candidates = candidate_features.shape[1]
        context = torch.cat(
            (
                h_t.unsqueeze(1).expand(-1, candidates, -1),
                z_o.unsqueeze(1).expand(-1, candidates, -1),
                candidate_features,
                opponent_current.unsqueeze(1).expand(-1, candidates, -1),
            ),
            dim=-1,
        )
        return self.mdn(context)
