import torch
import torch.nn as nn

from config import InferConfig

# In / Out
# Method
# 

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
