import torch
import torch.nn.functional as F


# bivariate Gaussian log probability
# mixture log probability
# sigma clamp
# sampling
# covariance matrix 생성
# NLL

#! MDN Output과 실제 opponent trajectory를 비교해서 NLL Loss를 계산하는 파일
#! raw 출력 → 유효한 Gaussian 파라미터 → 실제 궤적의 확률 → NLL loss

# NLL 계산을 위해 표준편차는 0보다 커야하고, 상관계수는 -1과 1사이로 만들어 유효한 가우시안으로 만들기 위함.
# MDN Linear (raw value, 양음수, 0모두 나올 수 있음 Linear에서 나오기 때문에) → Gaussian의 표준편차(확률계산을 위함)로 쓰려면 반드시 0보다 커야함
def constrain_parameters(raw_scales):
    scales = F.softplus(raw_scales) + 1e-3
    return scales


# 실제로 관측한 상대의 전체 미래 궤적에 모델이 얼마나 높은 확률을 주었나? 를 측정
def bivariate_gaussian_log_prob(target, mean, scales):
    distribution = torch.distributions.Independent(
        torch.distributions.Normal(mean, scales), 1
    )
    return distribution.log_prob(target)

# 유효한 시점에 걸쳐 합하고, 모드 확률까지 반영해 최종 Prediction Loss인 NLL 계산
# 1. 한 시점의 점수, gaussian_log_prob이 실제 (s, x_tran) 위치의 log probability를 구함.
# 결과는 [B,K,H] 배치마다 각 모드, 미래 시점의 점수
# 2. MASKING : 0인 시점은 Loss에 넣지 않음.
# 3. 시간 합산 : 유효한 시점의 Log probability를 H축으로 더함.
# 4. 모드 확률 반영 : Logits를 Log softmax로 바꿔 각 모드의 Log 확률을 얻는다.
# 5. NLL : 위 결과에 음수를 붙이고 배치 평균을 냄. 실제 궤적에 높은 확률을 준 예측일수록 Loss가 낮아짐.
# 이 예측을 학습시킬 하나의 점수가 필요하기 때문에 NLL을 계산함.
# 실제로 관측된 상대 궤적에 모델이 얼마나 높은 확률을 주었는가? 를 학습용 Loss로 바꾸는 값
def trajectory_mixture_nll(target, mean, raw_scales, logits, mask):
    # 좌표 → 시간 → 모드 → 배치 순서로 계산
    # target:     [B, H, 2]
    # mean:       [B, K, H, 2]
    # raw_scales: [B, K, H, 2]
    # logits:     [B, K]
    # mask:       [B, H]

    #! 정답이 있는 시점을 표시 (정답 없는 지점은 제외)
    mask = mask.bool()
    valid_samples = mask.any(dim=-1)
    if not valid_samples.any():
        raise ValueError("유효한 미래 시점이 없습니다")

    scales = constrain_parameters(raw_scales)

    # 패딩 위치에 NaN이 있어도 확률 계산에 들어가지 않게 함
    safe_target = torch.where(
        mask.unsqueeze(-1), target, torch.zeros_like(target)
    )



    # 각 모드, 각 미래 시점의 log probability: [B, K, H]
    step_log_prob = bivariate_gaussian_log_prob(
        safe_target.unsqueeze(1), mean, scales
    )

    # 유효한 시점만 더해 모드별 전체 궤적 점수 생성: [B, K]
    step_log_prob = torch.where(
        mask.unsqueeze(1), step_log_prob, torch.zeros_like(step_log_prob)
    )
    trajectory_log_prob = step_log_prob.sum(dim=-1)

    # 전체 궤적에 대한 모드 확률을 한 번만 반영
    log_mode_prob = F.log_softmax(logits, dim=-1)
    nll = -torch.logsumexp(
        log_mode_prob + trajectory_log_prob, dim=-1
    )  # [B]

    return nll[valid_samples].mean()
