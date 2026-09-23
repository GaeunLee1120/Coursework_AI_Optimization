"""

Opponent Prediction Using MDN Decoder
Additionaly, when Ego trajectory encodes feature through Flatten + MLP

+ 2D Correlation + covariance may be possible
+ Encoder may be replaced

"""

from __future__ import annotations
from dataclasses import asdict, dataclass
from typing import NamedTuple
# Decoder
from enum import Enum, auto 

import torch
# Decoder
import torch.nn as nn   
import torch.nn.functional as F


class MDNOutput(NamedTuple):
    """Raw outputs of :class:`CandidateConditionedMDN`.

    Attributes:
        mode_logits: ``[B, C, K]`` trajectory-mode logits.
        mean: ``[B, C, K, H, D_state]`` Frenet-state means.
        raw_scales: ``[B, C, K, H, 2]`` unconstrained bivariate scales.
        raw_correlations: ``[B, C, K, H]`` unconstrained correlations.
    """

    mode_logits: Tensor
    mean: Tensor
    raw_scales: Tensor
    raw_correlations: Tensor

#! Predictor Config
@dataclass(frozen=True)
class MDNModelConfig:
    """Dimensions and hidden sizes used to construct the MDN."""

    h_dim: int
    z_o_dim: int
    horizon: int
    num_modes: int = 3
    candidate_dim: int = 2
    opponent_dim: int = 2
    state_dim: int = 2
    candidate_hidden_dim: int = 64
    context_hidden_dim: int = 128
    mode_embedding_dim: int = 16
    candidate_num_layers: int = 1
    dropout: float = 0.0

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
            "mode_embedding_dim",
            "candidate_num_layers",
        )
        for name in integer_fields:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

        if self.state_dim != 2:
            raise ValueError(
                "The initial MDN predicts a bivariate Frenet state "
                "(s, x_tran), so state_dim must be 2"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

#! Ego 미래 후보 궤적을 Feature로 만들기 위함 (MDN에 넣기 위해)
class CandidateEncoder(nn.Module):
    """Encode each ego candidate sequence with Flatten+GRU.

    Input:
        ego_candidates: ``[B, C, H, D_ego]``.
    Output:
        candidate_embeddings: ``[B, C, E]``.
    """

    def __init__()
     

    def forward(self, ego_candidates: Tensor) -> Tensor:
       
#! mdn stack (tonyduan)
class MixtureDensityNetwork(nn.Module):
    """
    Mixture density network.

    [ Bishop, 1994 ]

    Parameters
    ----------
    dim_in: int; dimensionality of the covariates
    dim_out: int; dimensionality of the response variable
    n_components: int; number of components in the mixture model
    """
    def __init__(self, dim_in, dim_out, n_components, hidden_dim, noise_type=NoiseType.DIAGONAL, fixed_noise_level=None):
        super().__init__()
        assert (fixed_noise_level is not None) == (noise_type is NoiseType.FIXED)
        num_sigma_channels = {
            NoiseType.DIAGONAL: dim_out * n_components,
            NoiseType.ISOTROPIC: n_components,
            NoiseType.ISOTROPIC_ACROSS_CLUSTERS: 1,
            NoiseType.FIXED: 0,
        }[noise_type]
        self.dim_in, self.dim_out, self.n_components = dim_in, dim_out, n_components
        self.noise_type, self.fixed_noise_level = noise_type, fixed_noise_level
        self.pi_network = nn.Sequential(
            nn.Linear(dim_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_components),
        )
        self.normal_network = nn.Sequential(
            nn.Linear(dim_in, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, dim_out * n_components + num_sigma_channels)
        )

    def forward(self, x, eps=1e-6):
        #
        # Returns
        # -------
        # log_pi: (bsz, n_components)
        # mu: (bsz, n_components, dim_out)
        # sigma: (bsz, n_components, dim_out)
        #
        log_pi = torch.log_softmax(self.pi_network(x), dim=-1)
        normal_params = self.normal_network(x)
        mu = normal_params[..., :self.dim_out * self.n_components]
        sigma = normal_params[..., self.dim_out * self.n_components:]
        if self.noise_type is NoiseType.DIAGONAL:
            sigma = torch.exp(sigma + eps)
        if self.noise_type is NoiseType.ISOTROPIC:
            sigma = torch.exp(sigma + eps).repeat(1, self.dim_out)
        if self.noise_type is NoiseType.ISOTROPIC_ACROSS_CLUSTERS:
            sigma = torch.exp(sigma + eps).repeat(1, self.n_components * self.dim_out)
        if self.noise_type is NoiseType.FIXED:
            sigma = torch.full_like(mu, fill_value=self.fixed_noise_level)
        mu = mu.reshape(-1, self.n_components, self.dim_out)
        sigma = sigma.reshape(-1, self.n_components, self.dim_out)
        return log_pi, mu, sigma

    def loss(self, x, y):
        log_pi, mu, sigma = self.forward(x)
        z_score = (y.unsqueeze(1) - mu) / sigma
        normal_loglik = (
            -0.5 * torch.einsum("bij,bij->bi", z_score, z_score)
            -torch.sum(torch.log(sigma), dim=-1)
        )
        loglik = torch.logsumexp(log_pi + normal_loglik, dim=-1)
        return -loglik

    def sample(self, x):
        log_pi, mu, sigma = self.forward(x)
        cum_pi = torch.cumsum(torch.exp(log_pi), dim=-1)
        rvs = torch.rand(len(x), 1).to(x)
        rand_pi = torch.searchsorted(cum_pi, rvs)
        rand_normal = torch.randn_like(mu) * sigma + mu
        samples = torch.take_along_dim(rand_normal, indices=rand_pi.unsqueeze(-1), dim=1).squeeze(dim=1)
        return samples

#! 최종적으로 우리가 구현하고자 하는 Predictor 
class CandidateConditionedMDN(nn.Module):
