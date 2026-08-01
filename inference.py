import torch
import torch.nn as nn
from torch.distributions import Normal

class Inference(nn.Module):
    def __init__(self, cfg: InferConfig, z_o_dim=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_o_dim, 32), nn.ReLU(),
            nn.Linear(32, 2)   # (mu, log_sigma)
        )
        self.decoder = nn.Linear(cfg.belief_dim, 4)  # z -> 상대 다음 관측 예측 (recon용)
        self.beta = cfg.beta

    def forward(self, z_O):
        mu, log_sigma = self.net(z_O).chunk(2, dim=-1)
        sigma = torch.nn.functional.softplus(log_sigma) + 1e-6
        belief = Normal(mu, sigma)
        return belief  # b_t = N(mu, sigma)

    def loss(self, belief, z_O, opp_next_obs_gt):
        z = belief.rsample()                     # K=1
        pred = self.decoder(z)
        recon_loss = torch.nn.functional.mse_loss(pred, opp_next_obs_gt)
        prior = Normal(torch.zeros_like(belief.mean), torch.ones_like(belief.stddev))
        kl_loss = torch.distributions.kl_divergence(belief, prior).mean()
        return recon_loss + self.beta * kl_loss