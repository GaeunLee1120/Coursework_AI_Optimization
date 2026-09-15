import math

import torch
import torch.nn as nn

from config import PredConfig

# Goal : belief와 context, ego candidate trajectories를 입력으로 받아서, 각 타입별로 mean, sigma를 계산하고, belief와 함께 return
# Input : belief (확률분포, 3차원), context (상황에 대한 정보), candidate (ego가 실행할 수 있는 행동 후보, T=18스텝짜리)
# Output : mean (타입마다 (T,2) = [Δs, e_lat_opp] × T스텝), sigma (타입마다 (T,2), diagonal 가정), weight (3차원)

# Context
# e_lat_opp는 이미 H_t/context 안에 "현재" 값으로 들어있음 (context 파악에서 중요한 항)
# 여기서 새로 예측하는 건 그 값의 "미래" 버전 -> target도 (T,2) = (Δs, e_lat_opp)×T스텝이 됨.
# covariance는 diagonal로 가정: (1) 차원끼리(Δs vs e_lat_opp) 독립, (2) 스텝끼리(t=1..T) 독립.

# Multi step prediction
# decision이 평가하는 candidate가 한 순간이 아니라, T=18 step (1.8s)짜리 궤적 전체임.
# 그 궤적이 안전한지 판단하려면, 지금 당장 뿐 아니라 "그 1.8초 동안 언제든" 상대와 부딪힐 가능성이 있는지 알아야함
# 한 스텝만 예측하면 지금 당장은 괜찮다만 알 수 있고, 조금 뒤에 발생할 위험은 못 봄 = 그래서 candidate 길이만큼 상대 예측도 같이 뻗어야함.
# 방식
# one-shot 방식: 순차적으로 T번 굴리지 않고, 한 번의 forward로 T스텝 전체를 동시에 예측.
# 스텝 간 상관관계는 여기선 반영 안 됨 -> 나중에 autoregressive로 전환 가능 (original)

# 레이어 2 (확장)
# mode 레이어(타입 하나당 1쌍 -> K쌍 + mode_weight)는 아직 없음 — "성향을 확실히 알면 행동이
# 하나의 봉우리로 정해진다"고 가정한 상태. 나중에 확장 가능 (레이어 하나 더 쌓기)

class Prediction(nn.Module): 

    #! Init
    def __init__(self, cfg: PredConfig, ctx_dim: int, T: int):
        super().__init__()
        self.cfg = cfg
        self.n_types = cfg.n_types
        self.T = T
        cand_dim = T * 2

        
        fusion_in = self.n_types + ctx_dim + cand_dim  # [type_onehot, context, flatten(candidate)]
        self.fuse = nn.Sequential(
            nn.Linear(fusion_in, cfg.hidden_dim),
            nn.ReLU(),
        )

        # Multi step prediction
        # 한 Linear에서 (mean, log_sigma)를 T*2개씩(=T스텝 x [Δs,e_lat_opp]) 한 번에 뱉음
        self.head = nn.Linear(cfg.hidden_dim, T * 2 * 2)

    #! Return Multi hypothesis
    def forward(self, belief, context, candidate):
        """
        belief     : (B, n_types)
        context    : (B, ctx_dim)
        candidate  : (B, T, 2)
        """
        B = belief.shape[0]
        device = belief.device

        cand_flat = candidate.reshape(B, -1)                          # (B, T*2)
        type_embed = torch.eye(self.n_types, device=device)           # (n_types, n_types)

        # Mixture density Network
        # (B, n_types, *) 로 브로드캐스팅해서 타입 3개를 한 번에 계산 (for-loop 없이)
        type_exp = type_embed.unsqueeze(0).expand(B, -1, -1)
        ctx_exp = context.unsqueeze(1).expand(-1, self.n_types, -1)
        cand_exp = cand_flat.unsqueeze(1).expand(-1, self.n_types, -1)

        fusion_in = torch.cat([type_exp, ctx_exp, cand_exp], dim=-1)  # (B, n_types, fusion_dim)
        h = self.fuse(fusion_in)                                       # (B, n_types, hidden_dim)

        out = self.head(h).view(B, self.n_types, self.T, 2, 2)         # 마지막 축: [mean, log_sigma]
        mean = out[..., 0]                                              # (B, n_types, T, 2)
        log_sigma = torch.clamp(out[..., 1], -10, 2)                   # 수치 안정화
        sigma = torch.exp(log_sigma)                                    # 항상 양수 보장

        weight = belief   # (B, n_types) -- 타입 레이어만의 mixture weight (mode 없음)
        return mean, sigma, weight

    # "실제값" target: (B, T, 2) = candidate를 T스텝 다 실행한 뒤 실제 관측된 (Δs, e_lat_opp) 궤적 전체
    # Log likelihood : 모델이 만든 확률분포아래에서, 실제로 관측된 값이 나올 확률에 로그를 씌운 것
    # 즉, 내 예측이 실제 관측값을 얼마나 잘 설명하는가를 하나의 숫자로 나타낸 것 (여기다가 마이너스 붙인게 NLL, 이 값을 최소화하도록 학습시키면 모델이 점점 실제 관측값을 잘 맞히는 방향으로 수렴함.)
    # diagonal covariance라 "차원"(Δs vs e_lat_opp)과 "스텝"(t=1..T) 둘 다 독립으로 놓고 log-likelihood를 그냥 다 더함
    # belief(weight)는 궤적 전체에 딱 한 번만 곱함 -> 성향(type)은 그 candidate를 도는 동안 안 바뀐다고 가정하기 때문
    def nll_loss(self, mean, sigma, weight, target):
        """
        mean, sigma : (B, n_types, T, 2)
        weight      : (B, n_types)
        target      : (B, T, 2)
        """
        target_exp = target.unsqueeze(1)  # (B, 1, T, 2) -- 모든 타입과 브로드캐스팅

        log_n_per_step_per_dim = (
            -torch.log(sigma)
            - 0.5 * math.log(2 * math.pi)
            - (target_exp - mean) ** 2 / (2 * sigma ** 2)
        )                                                    # (B, n_types, T, 2)
        log_n = log_n_per_step_per_dim.sum(dim=(-2, -1))     # 차원+스텝 diagonal -> 다 더해서 (B, n_types)

        log_terms = torch.log(weight + 1e-8) + log_n         # log(belief[t]) + log(N_t)
        log_mix = torch.logsumexp(log_terms, dim=-1)          # 타입에 대해 "합의 log" (mixture)
        return -log_mix.mean()
