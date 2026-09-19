"""
metrics.py -- 평가 지표

세 묶음
-------
1) 예측 정확도   : trajectory_errors, nll_of_mixture
                   "예측이 상대의 실제 궤적을 얼마나 맞혔나"
2) 표현 진단     : probe_theta_correlation, per_axis_probe
                   "z_O가 실제로 theta 정보를 담았나"  <- 문제 1의 경보기
3) 위험도/레이싱 : collision_probability, racing_summary
                   Decision(E8)의 reward 재료 + 롤아웃 성능 지표

!! 2)번이 이 연구에서 특별히 중요하다.
   z_O는 정답이 없는 중간 표현이므로, NLL이 내려가는 것만으로는 z_O가
   "상대 정책"을 담았는지 알 수 없다. NLL은 운동학·맥락 정보만으로도 내려간다.
   probe는 z_O를 freeze한 뒤 theta를 복원해보는 유일한 직접 측정이다.
   probe가 낮으면 원인은 셋 중 하나:
     p(theta)가 너무 좁다 / M이 너무 짧다 / 데이터에 상호작용 구간이 없다
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np


# ============================================================
# 1) 예측 정확도
# ============================================================
def trajectory_errors(mean: np.ndarray, weight: np.ndarray, target: np.ndarray,
                      mode: str = "best") -> dict:
    """
    K갈래 예측을 실제 궤적과 비교한다.

    mean   : (N, K, T, 2)  각 갈래의 평균 궤적 [Δs, e_lat]
    weight : (N, K)        갈래 확률
    target : (N, T, 2)     실제 관측 궤적
    mode   : "best" = minADE (K갈래 중 가장 가까운 것으로 평가. 다봉 예측의 표준)
             "wta"  = weight로 가중 평균한 기대 오차

    returns: ADE/FDE를 종방향(long)/횡방향(lat)으로 분리해서 반환
      multi-modal 예측에서 평균 하나로 평가하면 갈래를 나누는 이득이 안 보이므로
      minADE를 기본으로 둔다.

    [gp-repo 출처] barcgp/common/utils/scenario_utils.py 의
      derive_lateral_long_error_from_true_traj(sim_data)
      가져온 것 : 예측 오차를 종방향/횡방향으로 분리해서 보는 지표 설계.
                  (원본은 예측 궤적을 local_to_global로 펼친 뒤 예측 heading
                   기준으로 dx,dy를 회전시켜 long/lat을 분리했다)
      바꾼 것   : 우리 출력이 이미 Frenet [Δs, e_lat]이라 회전이 불필요해
                  성분을 그대로 쓴다. 그리고 원본은 단일 궤적 예측이라
                  갈래 개념이 없었으므로 minADE(mode="best")를 새로 넣었다.
    """
    err = mean - target[:, None, :, :]                 # (N,K,T,2)
    dist = np.linalg.norm(err, axis=-1)                # (N,K,T)

    if mode == "best":
        k = np.argmin(dist.mean(axis=-1), axis=1)      # 궤적 평균거리가 최소인 갈래
        sel = err[np.arange(len(err)), k]              # (N,T,2)
    elif mode == "wta":
        sel = (err * weight[:, :, None, None]).sum(axis=1)
    else:
        raise ValueError(mode)

    return dict(
        ADE=float(np.linalg.norm(sel, axis=-1).mean()),
        FDE=float(np.linalg.norm(sel[:, -1, :], axis=-1).mean()),
        ADE_long=float(np.abs(sel[..., 0]).mean()),    # 종방향(Δs) 절대오차
        ADE_lat=float(np.abs(sel[..., 1]).mean()),     # 횡방향(e_lat) 절대오차
        FDE_long=float(np.abs(sel[:, -1, 0]).mean()),
        FDE_lat=float(np.abs(sel[:, -1, 1]).mean()),
    )


def nll_of_mixture(mean: np.ndarray, sigma: np.ndarray, weight: np.ndarray,
                   target: np.ndarray) -> float:
    """
    학습 loss와 같은 mixture NLL을 numpy로 다시 계산 (체크/보고용).
    diagonal covariance라 차원·스텝을 독립으로 놓고 log-likelihood를 더한다.
    """
    t = target[:, None, :, :]
    logn = (-np.log(sigma) - 0.5 * math.log(2 * math.pi)
            - (t - mean) ** 2 / (2 * sigma ** 2)).sum(axis=(-2, -1))   # (N,K)
    terms = np.log(weight + 1e-8) + logn
    m = terms.max(axis=-1, keepdims=True)
    return float(-(m.squeeze(-1) + np.log(np.exp(terms - m).sum(axis=-1))).mean())


# ============================================================
# 2) 표현 진단 (probe)
# ============================================================
def probe_theta_correlation(z_O: np.ndarray, theta_norm: np.ndarray) -> np.ndarray:
    """
    z_O로 theta의 각 축을 선형 복원했을 때의 상관계수. (closed-form linear probe)

    z_O        : (N, z_dim)
    theta_norm : (N, 4)
    returns    : (4,) 축별 피어슨 상관. 1에 가까우면 그 축이 z_O에서 식별 가능.

    해석 예:
      v_target   높음 + block_gain 높음 -> 상호작용을 읽고 있다 (원하는 결과)
      v_target   높음 + block_gain 낮음 -> 속도로만 맞히고 있다 (진단: 실패)
      둘 다 낮음                        -> z_O가 죽었다 (문제 1, 또는 배선 오류)
    """
    X = np.concatenate([z_O, np.ones((len(z_O), 1))], axis=1)     # bias 포함
    W, *_ = np.linalg.lstsq(X, theta_norm, rcond=None)            # 최소제곱 선형 probe
    pred = X @ W

    out = np.zeros(theta_norm.shape[1])
    for j in range(theta_norm.shape[1]):
        a, b = pred[:, j], theta_norm[:, j]
        if a.std() < 1e-9 or b.std() < 1e-9:
            out[j] = 0.0
        else:
            out[j] = float(np.corrcoef(a, b)[0, 1])
    return out


def per_axis_probe(z_O: np.ndarray, theta_norm: np.ndarray) -> dict:
    """상관 + R^2 + MAE를 함께 반환 (보고서용)."""
    X = np.concatenate([z_O, np.ones((len(z_O), 1))], axis=1)
    W, *_ = np.linalg.lstsq(X, theta_norm, rcond=None)
    pred = X @ W
    ss_res = ((pred - theta_norm) ** 2).sum(axis=0)
    ss_tot = ((theta_norm - theta_norm.mean(axis=0)) ** 2).sum(axis=0)
    return dict(corr=probe_theta_correlation(z_O, theta_norm),
                r2=1.0 - ss_res / np.maximum(ss_tot, 1e-9),
                mae=np.abs(pred - theta_norm).mean(axis=0))


def interaction_stratified_probe(z_O: np.ndarray, theta_norm: np.ndarray,
                                 min_gap: np.ndarray, gap_threshold: float = 1.5) -> dict:
    """
    상호작용 구간 / 비상호작용 구간으로 나눠 probe를 따로 본다.

    min_gap : (N,) 각 샘플의 최근접 |Δs|

    !! 하드 필터가 아니라 '층화 진단'인 이유
       비상호작용 샘플에는 theta 정보가 0이지만, predictor에게는 운동학·트랙
       추종 학습에 여전히 유용하다. 필터로 버리면 입력 분포가 편향되고
       (실제 주행에서 ego는 멀리 있는 상황도 만난다) 데이터량도 깎인다.
       그래서 전부 학습에 쓰고, '평가할 때만' 나눠 본다.
       상호작용 구간에서만 상관이 높은 것이 정상이고 기대되는 결과다.
    """
    near = min_gap <= gap_threshold
    out = {}
    for name, m in (("interaction", near), ("far", ~near)):
        out[name] = (per_axis_probe(z_O[m], theta_norm[m]) if m.sum() > 10
                     else None)
        out[name + "_n"] = int(m.sum())
    return out


# ============================================================
# 3) 위험도 / 레이싱 지표
# ============================================================
def _phi(x: np.ndarray) -> np.ndarray:
    """표준정규 CDF (erf 기반)."""
    from scipy.special import erf
    return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def collision_probability(mean: np.ndarray, sigma: np.ndarray, weight: np.ndarray,
                          tau_a: np.ndarray, d_s: float, d_e: float,
                          reduce: str = "max") -> np.ndarray:
    """
    Decision(E8)이 후보의 위험도로 쓸 스칼라. mean/sigma/weight를 전부 사용한다.

    mean, sigma : (N, K, T, 2)   [Δs, e_lat_opp]
    weight      : (N, K)
    tau_a       : (N, T, 2)      후보 궤적 [s, e_lat]  (Δs는 이미 tau_a 기준이므로
                                 종방향은 mean[...,0]을 그대로 간격으로 쓴다)
    d_s, d_e    : 충돌 판정 footprint (종/횡)
    reduce      : "max" = 궤적 중 가장 위험한 한 스텝 (권장)
                  "any" = 1 - prod(1-P_t)  스텝 독립 가정. 상관된 연속 스텝을
                          중복 계산해 위험을 과대평가하므로 보수적으로는 max가 낫다

    returns: (N,) [0,1] 충돌 확률

    diagonal Gaussian이라 종·횡이 독립 -> 각 방향 1-D 정규 CDF 차이의 곱으로
    해석적으로 계산된다 (erf 두 번, 비용 무시 수준).
    """
    mu_s, sd_s = mean[..., 0], sigma[..., 0]                    # 종방향 간격
    mu_e = mean[..., 1] - tau_a[:, None, :, 1]                  # 횡방향 간격
    sd_e = sigma[..., 1]

    p_s = _phi((d_s - mu_s) / sd_s) - _phi((-d_s - mu_s) / sd_s)
    p_e = _phi((d_e - mu_e) / sd_e) - _phi((-d_e - mu_e) / sd_e)
    p = p_s * p_e                                               # (N,K,T)

    if reduce == "max":
        p_traj = p.max(axis=-1)                                 # (N,K)
    elif reduce == "any":
        p_traj = 1.0 - np.prod(1.0 - p, axis=-1)
    else:
        raise ValueError(reduce)
    return (weight * p_traj).sum(axis=-1)                       # 갈래 가중 평균


def sigma_normalized_clearance(mean: np.ndarray, sigma: np.ndarray,
                               weight: np.ndarray, tau_a: np.ndarray) -> np.ndarray:
    """
    "몇 sigma만큼 여유가 있는가"의 최솟값. collision_probability의 더 단순한 대안.
    거리와 불확실성을 결합해서 본다는 점이 핵심 -- 거리와 sigma를 따로 feature로
    주면 "멀리 있을 때의 큰 sigma"와 "최근접 순간의 작은 sigma"가 구분되지 않는다.
    """
    gap = np.stack([mean[..., 0],
                    mean[..., 1] - tau_a[:, None, :, 1]], axis=-1)     # (N,K,T,2)
    z = np.linalg.norm(gap, axis=-1) / np.linalg.norm(sigma, axis=-1)
    return (weight * z.min(axis=-1)).sum(axis=-1)


def racing_summary(records: List[dict]) -> dict:
    """
    롤아웃 결과(E6/E9의 에피소드 레코드)에 대한 레이싱 지표 요약.

    [gp-repo 출처] barcgp/common/utils/scenario_utils.py 의 PostprocessData
      dataclass와 scripts/postprocess_data.py 의 집계 로직.
      가져온 것 : 어떤 지표를 봐야 하는가 -- win/crash/overtake rate,
                  종료 사유 집계, 위치 분포.
      바꾼 것   : 원본은 MPCC 두 대의 head-to-head 경주 전체를 평가해
                  win_rate/left_track_rate/infeasible_rate까지 봤다.
                  우리는 Stage 1에서 ego가 아직 RL이 아니므로(후보 휴리스틱)
                  승패 대신 collision/off_track/completed rate와 최근접 간격
                  분포를 본다. 최근접 간격이 상호작용 강도의 직접 지표이고,
                  그것이 z_O 학습 가능성을 결정하기 때문이다.
                  win_rate/infeasible은 E9(RL 학습) 단계에서 추가한다.
    """
    n = len(records)
    if n == 0:
        return {}
    term = {}
    for r in records:
        term[r.get("terminated")] = term.get(r.get("terminated"), 0) + 1

    gaps = [abs(s["target"][:, 0]).min() for r in records for s in r["samples"]]
    lat = [np.abs(s["target"][:, 1]).max() for r in records for s in r["samples"]]
    final_ds = [r["samples"][-1]["target"][-1, 0] for r in records if r["samples"]]

    return dict(
        n_episodes=n,
        n_samples=sum(len(r["samples"]) for r in records),
        collision_rate=term.get("collision", 0) / n,
        off_track_rate=term.get("off_track", 0) / n,
        completed_rate=term.get(None, 0) / n,
        min_gap_median=float(np.median(gaps)) if gaps else None,
        min_gap_p10=float(np.percentile(gaps, 10)) if gaps else None,
        max_lat_median=float(np.median(lat)) if lat else None,
        # 최종 Δs < 0 이면 ego가 상대를 앞질렀다는 뜻 (추월 지표)
        overtake_rate=float(np.mean([d < 0 for d in final_ds])) if final_ds else None,
    )
