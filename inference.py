import torch
import torch.nn as nn
from torch.distributions import Normal

from config import InferConfig

# Inference module: z_O(16dim) -> belief
class Inference(nn.Module):
    def __init__(self, cfg: InferConfig, z_o_dim=16):

        # VAE = Encoder -> Latent Space(Distribution) -> Decoder
        # 2 Network (Encoder & Decoder) + KL Loss
        super().__init__()

        #* belief를 만드는 Linear 네트워크 + ReLU (encoder) : z_O -> (mu, log_sigma, N(μ,σ))
        "Input 16 -> linear 32(hidden layer, 완충용) -> ReLU -> Output Linear 2, μ,σ"
        self.net = nn.Sequential(
            nn.Linear(z_o_dim, 32), nn.ReLU(),  #* Activatioin Function ReLU -> 음수는 0으로, 양수는 그대로 (비선형 패턴을 학습할 수 있도록)
            nn.Linear(32, 2)   # (mu, log_sigma)
        )

        #* belief가 opponent의 next observation을 얼마나 잘 reconstruction하는지 평가하는 Linear Network(decoder)
        " Input 1 -> Linear -> Output 4 (Δs, e_lat_opp, v_opp, a_opp) "
        self.decoder = nn.Linear(cfg.belief_dim, 4)  # z -> 상대 다음 관측 예측 (recon용)

        #* KL Loss weight
        self.beta = cfg.beta

    # Forward: z_O -> belief (실제 belief를 만드는 부분)
    def forward(self, z_O):
        mu, log_sigma = self.net(z_O).chunk(2, dim=-1)
        sigma = torch.nn.functional.softplus(log_sigma) + 1e-6 #* 표준 편차가 0에 너무 가까워져서 Distribution이 NaN이 되는 것을 방지
        belief = Normal(mu, sigma)  #* N(μ,σ)
        return belief  #* b_t = N(mu, sigma)


    # 이 belief가 얼마나 잘 상대 다음 관측을 재구성하는지 평가하기 위해서 구성한 (Loss) -> backprop으로 학습
    def loss(self, belief, z_O, opp_next_obs_gt):
        z = belief.rsample()                     #* Reparameteratization trick(계산 중 샘플링을 미분 가능하게 만드는 트릭), z=μ+σ⋅ϵ,ϵ∼N(0,1), K=1
        pred = self.decoder(z)

        recon_loss = torch.nn.functional.mse_loss(pred, opp_next_obs_gt)    #* 예측한 값이랑 실제 다음 관측이랑 얼마나 다른가? (mse)
        prior = Normal(torch.zeros_like(belief.mean), torch.ones_like(belief.stddev))
        kl_loss = torch.distributions.kl_divergence(belief, prior).mean()   #* posterior가 prior에서 너무 멀어지지 않도록 KL Loss를 계산 (KL Divergence)

        return recon_loss + self.beta * kl_loss #* ELBO (VAE를 학습시키는 목적함수, 추정값이 얼마나 좋은지 채점하는 점수)
                #* every step마다 새로 만든 belief(=posterior)가 prior(=N(0,1), 관측을 하나도 못 봤을 때의 기본 값)에서 너무 멀어지지 않도록 KL Loss를 계산해서 합산