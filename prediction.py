"""
prediction.py — [4] Prediction (학습됨, Inference의 decoder 겸용)

forward(z_samples: (B, K, 2), opp_ctx: (B, 4), tau_ego: (B, 18, 2)) -> tau_opp_pred: (B, K, 18, 2)

입력 전처리 (필수): tau_ego의 s를 시작점(tau_ego[:,0,0]) 기준 상대좌표로 바꾼다.
  s는 누적값이라 수백까지 커져 그대로 넣으면 학습이 안 된다.

출력 좌표계: tau_ego와 동일하게 상대 s. 시각화 시 ego.s를 더해서 복원한다.
"""
import math

import torch
import torch.nn as nn

from config import PredConfig


def positional_encoding(t: int, dim: int, device=None, dtype=None) -> torch.Tensor:
    """ sinusoidal positional encoding, (dim,) """
    i = torch.arange(dim // 2, device=device, dtype=dtype)
    freq = torch.exp(-math.log(10000.0) * (2 * i / dim))
    angle = t * freq
    return torch.cat([torch.sin(angle), torch.cos(angle)], dim=-1)


class Prediction(nn.Module):
    def __init__(self, cfg: PredConfig, belief_dim: int = 2):
        super().__init__()
        self.cfg = cfg
        self.T = cfg.horizon
        self.belief_dim = belief_dim

        ctx_in = belief_dim + cfg.opp_ctx_dim + self.T * 2
        self.ctx_mlp = nn.Sequential(
            nn.Linear(ctx_in, cfg.ctx_hidden), nn.ReLU(),
            nn.Linear(cfg.ctx_hidden, cfg.ctx_hidden), nn.ReLU(),
        )

        step_in = cfg.ctx_hidden + belief_dim + cfg.pos_dim
        self.step_mlp = nn.Sequential(
            nn.Linear(step_in, cfg.dec_hidden), nn.ReLU(),
            nn.Linear(cfg.dec_hidden, cfg.dec_hidden), nn.ReLU(),
            nn.Linear(cfg.dec_hidden, 2),
        )

    def forward(self, z_samples: torch.Tensor, opp_ctx: torch.Tensor,
                tau_ego: torch.Tensor) -> torch.Tensor:
        B, K, _ = z_samples.shape
        T = tau_ego.shape[1]
        assert T == self.T, f"horizon mismatch: got {T}, expected {self.T}"

        tau_ego_rel = tau_ego.clone()
        tau_ego_rel[..., 0] = tau_ego_rel[..., 0] - tau_ego[:, 0:1, 0]

        z_flat = z_samples.reshape(B * K, self.belief_dim)
        ctx_flat = opp_ctx.unsqueeze(1).expand(B, K, self.cfg.opp_ctx_dim).reshape(B * K, self.cfg.opp_ctx_dim)
        tau_flat = tau_ego_rel.unsqueeze(1).expand(B, K, T, 2).reshape(B * K, T * 2)

        ctx = self.ctx_mlp(torch.cat([z_flat, ctx_flat, tau_flat], dim=-1))   # (B*K, ctx_hidden)

        pos_table = torch.stack(
            [positional_encoding(t, self.cfg.pos_dim, device=ctx.device, dtype=ctx.dtype)
             for t in range(T)], dim=0)                                       # (T, pos_dim)

        out = torch.empty(B * K, T, 2, device=ctx.device, dtype=ctx.dtype)
        for t in range(T):
            pos = pos_table[t].unsqueeze(0).expand(B * K, -1)
            step_in = torch.cat([ctx, z_flat, pos], dim=-1)
            out[:, t] = self.step_mlp(step_in)

        return out.reshape(B, K, T, 2)
