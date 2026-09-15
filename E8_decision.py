"""
Decision

15개 후보와 9개 가설을 전부 하나의 
feature vector로 압축해서, 
PPO 정책 하나가 15개 중 argmax를 뽑게 한다. 
게임이론 요소는 "belief 가중 기댓값(Bayesian best response)" 
하나만 남긴다.
    
"""

# Goal : 게임이론 아래에서 belief로 가중화된 multi hypothesis들과 ego candidates를 가지고
# ppo가 15개 candidates 중에 argmax를 뽑게 한다.
# Input : multi hypothesis (from prediction) + ego candidate trajectories
# Output : argmax trajectory [k]

# 예시
def decision_forward(h, belief, candidates, hypotheses):
    # hypotheses[a] = 9개 (mean, sigma, weight), a는 candidate 인덱스
    
    features = []
    for a, cand in enumerate(candidates):
        # 이 candidate에 대해 9개 가설을 belief 가중 기댓값으로 요약
        exp_dist = sum(w * min_dist(cand, hyp.mean) for hyp in hypotheses[a] for w in [hyp.weight])
        exp_unc  = sum(w * hyp.sigma.mean() for hyp in hypotheses[a])
        prog     = cand[-1,0] - cand[0,0]
        features.append([prog, exp_dist, exp_unc])   # (3,) per candidate

    feat_matrix = stack(features)          # (15, 3)
    x = concat(h, belief, flatten(feat_matrix))    # (32+3+45,)

    logits = policy_net(x)                  # → (15,)
    k = sample(logits) if training else argmax(logits)
    return k
