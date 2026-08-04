import torch
import torch.nn as nn
from torch.distributions import Normal

from config import InferConfig

# Inference module: z_O(16dim) -> belief
#
# [변경점] belief_dim 이 1 → 2 가 됐다.
#   env의 숨은 성향이 연속 2차원 p=[p_aggr, p_block] 이므로, belief도 2차원 사후분포여야
#   "종방향 공격성"과 "횡방향 블로킹"을 따로 표현할 수 있다.
#   1차원이면 두 인자가 한 축에 뭉개져서 Prediction이 갈래를 나눌 수 없다.

class Inference(nn.Module):
    def __init__(self, cfg: InferConfig, z_o_dim=16):

        # VAE = Encoder -> Latent Space(Distribution) -> Decoder
        # 2 Network (Encoder & Decoder) + KL Loss
        super().__init__()
        self.cfg = cfg
        self.belief_dim = cfg.belief_dim

        #* belief를 만드는 Linear 네트워크 + ReLU (encoder) : z_O -> (mu, log_sigma, N(μ,σ))
        " Input 16 -> Linear 32(hidden layer, 완충용) -> ReLU -> Output Linear 2*belief_dim (μ, log σ) "
        self.net = nn.Sequential(
            nn.Linear(z_o_dim, 32), nn.ReLU(),  #* ReLU -> 음수는 0으로, 양수는 그대로 (비선형 패턴 학습)
            nn.Linear(32, 2 * cfg.belief_dim)   # (mu, log_sigma) 각 belief_dim 차원
        )

        #* belief가 opponent의 next observation을 얼마나 잘 reconstruction하는지 평가하는 Linear Network(decoder)
        " Input belief_dim -> Linear -> Output 4 : (Δs, e_lat_opp, v_opp, a_opp) "
        self.decoder = nn.Linear(cfg.belief_dim, 4)

        #* KL Loss weight
        self.beta = cfg.beta
        #* (선택) belief.mean 을 실제 personality에 직접 맞추는 supervised 항의 가중치.
        #  기본 0.0 = 완전 unsupervised(VAE). >0으로 켜면 belief 축이 성향 축과 정렬돼 해석이 쉬워진다.
        self.lambda_sup = cfg.lambda_sup

    # Forward: z_O -> belief (실제 belief를 만드는 부분)
    def forward(self, z_O):
        mu, log_sigma = self.net(z_O).chunk(2, dim=-1)   # 각각 (batch, belief_dim)
        sigma = torch.nn.functional.softplus(log_sigma) + 1e-6  #* σ→0 으로 인한 NaN 방지
        belief = Normal(mu, sigma)  #* N(μ,σ), event shape = (belief_dim,)
        return belief  #* b_t = N(mu, sigma)

    # 이 belief가 얼마나 잘 상대 다음 관측을 재구성하는지 평가하기 위해서 구성한 (Loss) -> backprop으로 학습
    def loss(self, belief, z_O, opp_next_obs_gt, personality_gt=None):
        """
        opp_next_obs_gt : (batch, 4) — env.opp_next_obs()
        personality_gt  : (batch, 2) — env.opp_personality. lambda_sup>0 일 때만 쓰인다(진단용).
        """
        #* Reparameterization trick: z = μ + σ·ε, ε~N(0,1) — 샘플링을 미분 가능하게
        K = max(1, self.cfg.K_samples)
        recon_loss = 0.0
        for _ in range(K):
            z = belief.rsample()
            pred = self.decoder(z)
            recon_loss = recon_loss + torch.nn.functional.mse_loss(pred, opp_next_obs_gt)
        recon_loss = recon_loss / K

        prior = Normal(torch.zeros_like(belief.mean), torch.ones_like(belief.stddev))
        #* posterior가 prior에서 너무 멀어지지 않도록 (KL Divergence). belief_dim>1 이라 sum(dim=-1) 후 평균
        kl_loss = torch.distributions.kl_divergence(belief, prior).sum(dim=-1).mean()

        total = recon_loss + self.beta * kl_loss   #* ELBO

        if self.lambda_sup > 0.0 and personality_gt is not None:
            sup = torch.nn.functional.mse_loss(belief.mean, personality_gt)
            total = total + self.lambda_sup * sup

        return total