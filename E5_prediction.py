import torch
import torch.nn as nn
import torch.nn.functional as F

from config import PredConfig

# Goal : belief(상대 성향) + ego candidate 궤적을 보고, 상대가 어떻게 반응할지(Δs)를
#        "타입(성향) × 모드(행동 패턴)"의 다봉분포(Mixture Density)로 예측한다.
# Method : type별 MLP 인코딩 + MDN head (mean, sigma, mode_w)
# Input  : belief (n_types,), opp_ctx = Representation의 h_t (ctx_dim,), -> "주행 맥락(Context)"
#          candidates = Generation이 뱉은 ego 후보 궤적 list[(T, 2)]
# Output : mean, sigma, weight : 각각 (n_cand, n_types, n_modes) -> covariance는 diagonal로 가정 (서로 일단 독립, corelation은 나중에 생각)
#          weight[c, t, m] = mode_w[c, t, m] * belief[t]
#          -> belief는 타입에 대해 합 1, mode_w는 모드에 대해 합 1이라
#             Σ_t Σ_m weight[c,t,m] = Σ_t belief[t] * 1 = 1 (재정규화 없이도 이미 유효한 mixture weight)

class Prediction(nn.Module):
    def __init__(self, cfg: PredConfig, ctx_dim=32, cand_dim=36):
        super().__init__()
        self.cfg = cfg
        self.n_types = cfg.n_types  # 어떤 성향인가? [aggressive, conservative, neutral] = 3
        self.n_modes = cfg.n_modes  # 어떤 행동 패턴인가? [keep, change_lane, stop] = 3

        fusion_in = self.n_types + ctx_dim + cand_dim  # [type_embed, opp_ctx, flatten(cand)]
        # 왜 flatten(cand)인가? -> candidate는 (T, 2)인데, Δs를 예측할 때는 T개를 한 번에 보고 싶음. 
        # 따라서 Tx2를 flatten해서 하나의 벡터로 만들고, 그걸 후보 하나의 representation으로 봄.
        self.fuse = nn.Sequential(
            nn.Linear(fusion_in, cfg.hidden_dim),
            nn.ReLU(),
        )
        # 한 Linear에서 mean/log_sigma/mode_logit을 모드 개수만큼씩 한 번에 뱉고 나중에 쪼갠다.
        self.mdn_head = nn.Linear(cfg.hidden_dim, self.n_modes * 3)

    def _mdn(self, ctx):
        # ctx: (..., hidden_dim) -> mean, sigma, mode_w: (..., n_modes)
        mean, log_sigma, mode_logit = self.mdn_head(ctx).chunk(3, dim=-1)
        log_sigma = torch.clamp(log_sigma, -10, 2)   # 수치 안정화
        sigma = torch.exp(log_sigma)                  # 항상 양수 보장
        mode_w = F.softmax(mode_logit, dim=-1)         # 모드에 대해 합 1
        return mean, sigma, mode_w

    def forward(self, belief, opp_ctx, candidates):
        """
        belief     : (n_types,)          Inference가 뱉은 상대 성향 belief
        opp_ctx    : (ctx_dim,)           Representation이 뱉은 h_t
        candidates : list[(T, 2) array]   Generation이 뱉은 ego 후보 궤적들 (numpy 또는 tensor)
        """
        device = opp_ctx.device
        cand_stack = torch.stack([
            torch.as_tensor(c, dtype=torch.float32, device=device).reshape(-1)
            for c in candidates
        ])  # (n_cand, cand_dim)
        n_cand = cand_stack.shape[0]

        type_embed = torch.eye(self.n_types, device=device)  # (n_types, n_types), 행 하나가 one-hot

        # (n_cand, n_types, *) 로 브로드캐스팅해서 후보x타입 조합을 한 번에 계산
        cand_exp = cand_stack.unsqueeze(1).expand(-1, self.n_types, -1)                  # (n_cand, n_types, cand_dim)
        ctx_exp = opp_ctx.view(1, 1, -1).expand(n_cand, self.n_types, -1)                # (n_cand, n_types, ctx_dim)
        type_exp = type_embed.unsqueeze(0).expand(n_cand, -1, -1)                        # (n_cand, n_types, n_types)

        fusion_in = torch.cat([type_exp, ctx_exp, cand_exp], dim=-1)  # (n_cand, n_types, fusion_dim)
        h = self.fuse(fusion_in)                                      # (n_cand, n_types, hidden_dim)
        mean, sigma, mode_w = self._mdn(h)                            # 각각 (n_cand, n_types, n_modes)

        weight = mode_w * belief.view(1, self.n_types, 1)             # mode_w * belief[t]

        return mean, sigma, weight

    def nll_loss(self, mean, sigma, weight, target):
        """
        mean, sigma, weight : forward()가 뱉은 (n_cand, n_types, n_modes) 텐서
        target              : (n_cand,) 그 candidate가 실제로 실행됐을 때 관측된 상대의 Δs
        """
        n_cand, n_types, n_modes = mean.shape
        mean = mean.reshape(n_cand, n_types * n_modes)      # type x mode를 하나의 flat mixture로
        sigma = sigma.reshape(n_cand, n_types * n_modes)
        weight = weight.reshape(n_cand, n_types * n_modes)

        y = target.view(n_cand, 1)  # 브로드캐스팅으로 모든 mixture 성분과 동시에 비교
        log_prob = torch.distributions.Normal(mean, sigma).log_prob(y)            # (n_cand, n_types*n_modes)
        log_mix = torch.logsumexp(torch.log(weight + 1e-8) + log_prob, dim=-1)     # "합의 log" -> logsumexp로 안정화
        return -log_mix.mean()  # NLL, 배치 평균
