import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from source_codes.config import PredConfig

# ============================================================
# E5. 예측기 -- Mixture Density Network (MDN), one-shot multi-step
# ============================================================
# Goal  : z_O(상대 정책) + h_t(주행 맥락) + ego 후보 궤적 하나를 받아
#         상대의 미래 궤적을 K갈래 확률분포로 뱉는다
#
# Input : z_O (B, z_dim), context=h_t (B, ctx_dim), candidate=tau_a (B, T, 2)
# Output: mean   (B, K, T, 2)   각 갈래의 평균 궤적      <- MDN의 mu
#         sigma  (B, K, T, 2)   각 갈래의 표준편차        <- MDN의 sigma
#         weight (B, K)         각 갈래의 확률(softmax)   <- MDN의 pi
#
# ------------------------------------------------------------
# [이 파일이 MDN인 근거]
# MDN = 신경망이 '점 하나'가 아니라 '가우시안 혼합의 파라미터 3종'을 출력하고,
#       mixture negative log-likelihood로 학습하는 구조.
#
#   GP  : 출력이 단일 가우시안       -> (mean, variance)          2종
#   MDN : 출력이 K개 가우시안의 혼합 -> (pi_k, mean_k, sigma_k)    3종
#
# 이 클래스의 구현 대응:
#   pi_k      <- self.head_weight  -> softmax  (forward의 weight)
#   mean_k    <- self.head_dist    -> out[...,0]
#   sigma_k   <- self.head_dist    -> exp(clamp(out[...,1]))
#   학습 loss <- nll_loss() : logsumexp_k [ log pi_k + sum_{t,d} log N(y|mu,sigma) ]
#
# p(y | x) = sum_{k=1..K} pi_k(x) * prod_{t=1..T} prod_{d=1..2} N(y_td | mu_ktd, sigma_ktd)
#
#   K=1로 두면 GP와 동일한 단일 가우시안 회귀로 축퇴한다.
#   K>1일 때 비로소 다봉(multi-modal) 분포를 표현한다 -- 같은 상대라도
#   왼쪽으로 막을지 오른쪽으로 막을지 두 갈래가 되는 상황.
#
# ------------------------------------------------------------
# [gp-repo에서 가져오지 않은 것 -- 의도적]
#   barcgp/prediction/gpytorch_models.py (GP 모델 정의)와
#   barcgp/prediction/abstract_gp_controller.py 의 sample_traj_gp_par()
#   (autoregressive rollout)은 가져오지 않았다.
#   전자는 이 MDN이 대체하고, 후자는 아래 one-shot 결정으로 대체된다.
#   가져온 것은 데이터 정규화 패턴(pull_samples)과 학습 루프 골격뿐이며
#   각각 E7_train.py에 출처를 주석으로 달았다.
#
# ------------------------------------------------------------
# [one-shot이란]
#   T스텝 전체를 forward "1회"로 만든다는 뜻. 출력 스텝이 1이라는 뜻이 아니다.
#   이것도 엄연히 multi-step prediction이다.
#
#     one-shot        : 후보 궤적 T스텝 전체 입력 -> T스텝 전체 출력, forward 1회
#     autoregressive  : ego 예측의 t번째 한 스텝 입력 -> 1스텝 출력, forward T회
#
#   one-shot을 택한 이유 셋:
#    (1) 계산량 -- 후보 5개 x 1 forward = 5회.
#        autoregressive면 5 x K x T x M_samples 순차 forward가 되어 RL 학습 불가.
#    (2) MDN 궁합 -- 매 스텝 샘플링하면 T스텝 후 모드가 K^T로 흩어져 갈래
#        정체성이 사라진다. "K갈래 가설"이 성립하려면 모드를 궤적당 한 번 골라야
#        하고, 그래서 weight가 (B,K)로 궤적당 하나다 (스텝별이 아니다).
#    (3) exposure bias 없음 -- decision이 실제로 쓰는 multi-step 목적함수를
#        직접 최적화한다 (1-step teacher forcing -> T-step 추론 불일치가 없다).
#
#   대가: 스텝 간 독립 가정 -> coherent한 궤적 샘플을 못 뽑는다.
#         Decision(E8)이 per-step marginal(평균/분산)만 쓰므로 현재는 문제없다.
#
# ------------------------------------------------------------
# [조건부 예측]
#   후보 궤적을 입력으로 받으므로 "내가 이 계획을 실행하면 상대가 어떻게
#   반응하나"라는 반사실적(counterfactual) 예측이다. 데이터 수집(E6)에서 ego가
#   후보 하나를 골라 T스텝 그대로 실행하므로(full commit) 계획 전체를 조건으로
#   주는 것이 맞다.
#
# ------------------------------------------------------------
# [출력 좌표 -- Decision이 쓰는 방식]
#   출력 2개 차원은 [Δs, e_lat_opp]이고, Δs는 tau_a의 계획 위치 기준 상대값이다.
#   따라서 스텝 t에서
#       종방향 간격 = mean[...,t,0]                   (불확실성 sigma[...,t,0])
#       횡방향 간격 = mean[...,t,1] - tau_a[t,1]      (불확실성 sigma[...,t,1])
#   ego 후보는 결정론적이므로 평균만 이동시키고 분산은 그대로다.
#   -> metrics.collision_probability()가 이 관계를 그대로 써서 위험도를 낸다.
# ============================================================


class MDNPredictor(nn.Module):
    """Mixture Density Network 예측기. (pi, mu, sigma) 3종을 출력한다."""

    def __init__(self, cfg: PredConfig, z_dim: int, ctx_dim: int, T: int):
        super().__init__()
        self.cfg = cfg
        self.K = cfg.n_modes          # mixture component(행동 모드) 개수
        self.T = T
        cand_dim = T * 2

        fusion_in = z_dim + ctx_dim + cand_dim   # [z_O, h_t, flatten(tau_a)]
        self.fuse = nn.Sequential(
            nn.Linear(fusion_in, cfg.hidden_dim),
            nn.ReLU(),
        )

        # --- MDN head 1: mu 와 log_sigma ---
        # K갈래 x T스텝 x [Δs,e_lat] x (mean, log_sigma) 를 한 Linear에서
        self.head_dist = nn.Linear(cfg.hidden_dim, self.K * T * 2 * 2)

        # --- MDN head 2: mixture weight pi ---
        # 궤적당 하나(스텝별이 아님). 갈래 정체성이 유지되는 이유.
        self.head_weight = nn.Linear(cfg.hidden_dim, self.K)

    # --------------------------------------------------------
    def forward(self, z_O, context, candidate):
        """
        z_O       : (B, z_dim)     상대 정책 잠재벡터
        context   : (B, ctx_dim)   h_t, 주행 맥락
        candidate : (B, T, 2)      ego 후보 궤적 tau_a = [s, e_lat]

        후보가 여러 개일 때(A개)는 호출부에서 펼쳐서 한 번에 넣는다:
            z_rep  = z_O.repeat_interleave(A, 0)        # (B*A, z_dim)
            c_rep  = context.repeat_interleave(A, 0)    # (B*A, ctx_dim)
            t_flat = candidates.reshape(B*A, T, 2)
            mean, sigma, w = pred(z_rep, c_rep, t_flat)
            mean = mean.view(B, A, K, T, 2)   # ...

        returns: (mean, sigma, weight) = (mu, sigma, pi)
        """
        B = z_O.shape[0]

        cand_flat = candidate.reshape(B, -1)                      # (B, T*2)
        x = torch.cat([z_O, context, cand_flat], dim=-1)          # (B, fusion_in)
        h = self.fuse(x)                                           # (B, hidden_dim)

        # mu, sigma
        out = self.head_dist(h).view(B, self.K, self.T, 2, 2)      # 마지막 축 [mean, log_sigma]
        mean = out[..., 0]                                          # (B, K, T, 2)
        log_sigma = torch.clamp(out[..., 1],
                                self.cfg.log_sigma_min,
                                self.cfg.log_sigma_max)             # 수치 안정화
        sigma = torch.exp(log_sigma)                                # 항상 양수 보장

        # pi
        weight = F.softmax(self.head_weight(h), dim=-1)             # (B, K), 합=1
        return mean, sigma, weight

    # --------------------------------------------------------
    def nll_loss(self, mean, sigma, weight, target):
        """
        Mixture negative log-likelihood -- MDN의 정식 학습 목적함수.

          -log p(y|x) = -logsumexp_k [ log pi_k + sum_{t,d} log N(y_td | mu, sigma) ]

        mean, sigma : (B, K, T, 2)
        weight      : (B, K)        pi
        target      : (B, T, 2)     상대의 실제 관측 궤적

        diagonal covariance이므로 차원(Δs vs e_lat)과 스텝(t=1..T)을 모두 독립으로
        놓고 log-likelihood를 더한다.
        weight는 궤적 전체에 딱 한 번만 곱한다 -> 갈래는 그 궤적을 도는 동안
        바뀌지 않는다 (one-shot을 택한 이유 (2)와 직접 연결된다).
        logsumexp를 쓰는 이유: log(sum(exp(.)))를 그대로 계산하면 언더플로우가 난다.
        """
        target_exp = target.unsqueeze(1)  # (B, 1, T, 2) -- 모든 갈래와 브로드캐스팅

        log_n_per_step_per_dim = (
            -torch.log(sigma)
            - 0.5 * math.log(2 * math.pi)
            - (target_exp - mean) ** 2 / (2 * sigma ** 2)
        )                                                    # (B, K, T, 2)
        log_n = log_n_per_step_per_dim.sum(dim=(-2, -1))     # 차원+스텝 독립 -> (B, K)

        log_terms = torch.log(weight + 1e-8) + log_n         # log pi_k + log N_k
        log_mix = torch.logsumexp(log_terms, dim=-1)          # 갈래에 대한 "합의 log"
        return -log_mix.mean()

    # --------------------------------------------------------
    @torch.no_grad()
    def sample(self, mean, sigma, weight, n: int = 1):
        """
        MDN 분포에서 궤적을 샘플링한다 (평가/시각화용).
        갈래 k를 pi에서 한 번 뽑고, 그 갈래의 가우시안에서 T스텝을 뽑는다.
        -> 모드가 궤적당 한 번만 결정되므로 갈래 정체성이 유지된다.

        returns: (B, n, T, 2)
        """
        B, K, T, D = mean.shape
        k = torch.multinomial(weight, n, replacement=True)            # (B, n)
        idx = k[:, :, None, None].expand(B, n, T, D)
        mu = torch.gather(mean, 1, idx)
        sd = torch.gather(sigma, 1, idx)
        return mu + sd * torch.randn_like(sd)


# 구 이름 호환 (E7 등에서 Prediction으로 참조 가능)
Prediction = MDNPredictor
