import torch
import torch.nn as nn

from config import InferConfig

# Inference module: z_O(16dim) -> belief 사후분포 파라미터(mu, logvar) -> K개 belief 샘플
#
# belief_dim 이 2인 이유: env의 숨은 성향이 연속 2차원 p=[p_aggr, p_block] 이므로,
#   belief도 2차원 사후분포여야 "종방향 공격성"과 "횡방향 블로킹"을 따로 표현할 수 있다.
#
# decoder는 여기 없다 — Prediction이 z_samples를 받아 그대로 decoder 역할을 겸한다.

class Inference(nn.Module):
    def __init__(self, cfg: InferConfig, z_o_dim=16):
        super().__init__()
        self.cfg = cfg
        self.belief_dim = cfg.belief_dim
        self.mu_head = nn.Linear(z_o_dim, cfg.belief_dim)
        self.logvar_head = nn.Linear(z_o_dim, cfg.belief_dim)

    def encode(self, z_O):
        mu = self.mu_head(z_O)
        logvar = torch.clamp(self.logvar_head(z_O), -10, 2)  #* 수치 안정성 필수
        return mu, logvar

    def reparameterize(self, mu, logvar, K=None):
        K = K or self.cfg.K
        sigma = torch.exp(0.5 * logvar)                       # (B, belief_dim)
        eps = torch.randn(mu.shape[0], K, self.belief_dim, device=mu.device, dtype=mu.dtype)
        return mu.unsqueeze(1) + sigma.unsqueeze(1) * eps      # (B, K, belief_dim)

    def kl_loss(self, mu, logvar):
        return -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(dim=-1).mean()
