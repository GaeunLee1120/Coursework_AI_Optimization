"""
prediction.py — [5] Prediction

계약 (I/O)
----------
입력
    belief      : Normal(mu, sigma)          — Inference 출력, event dim = belief_dim(=2)
    candidates  : list of τ_ego, 각 (T, 2)   — Generation 출력 (J <= 15개)
    opp_ctx     : (4,)  = (Δs, e_lat_opp, v_opp, a_opp)  — env.opp_ctx() / opp_next_obs()와 동일 스키마
출력
    (J, K, T, 2)   — 각 ego 후보마다 K=5개의 상대 반응 갈래
    불확실성 σ는 별도 필드가 아니라 "K개 갈래의 퍼짐"으로 사후 계산한다 (Decision이 std로 뽑아 씀).

다양성의 출처 = belief 샘플링 하나뿐 (No Noise)
------------------------------------------------
    z_k ~ N(mu, sigma), k=1..K   → 서로 다른 성향 가설 → 서로 다른 반응 궤적
    별도 noise를 더하지 않는다. belief.sigma가 작으면 K개가 겹치는 게 정상이고,
    그건 "상대를 확신한다"는 뜻이므로 오히려 옳은 동작이다.

왜 residual(잔차)로 예측하는가
------------------------------
    s는 누적값이라 수백 m까지 커진다. 이걸 MLP가 직접 뱉게 하면 스케일이 폭발한다.
    그래서 등속(constant-velocity) 기준선을 깔고 그 차이만 예측한다:
        s_pred[k] = s_opp + v_opp * k * dt + Δs_res[k]
        e_pred[k] = e_res[k]                       (e_lat은 ±2m로 이미 유계라 절대값 그대로)
    학습 타깃이 0 근처에 모이므로 수렴이 훨씬 빠르다.

모델
----
    MLP + positional encoding (가장 가벼운 sequence 디코더)
      context encoder : [z, opp_ctx, τ_ego(flatten)] -> ctx (128)
      per-step decoder: [ctx, pos_emb(k), τ_ego[k]]  -> (Δs_res, e) 를 T개 스텝 동시에
    RNN처럼 순차 루프를 돌지 않고 T개를 한 번에 병렬 계산한다. GRU/Transformer로 교체해도
    아래 forward()의 입출력 계약은 그대로 유지된다.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

from config import PredConfig, NormConfig


# ============================================================
# 0. 정규화 헬퍼 — 물리단위 ↔ 신경망 입력단위
# ============================================================
class Normalizer:
    def __init__(self, cfg: NormConfig = None):
        self.c = cfg or NormConfig()

    def opp_ctx(self, x: torch.Tensor) -> torch.Tensor:
        """ (…, 4) = (Δs, e_lat, v, a) """
        c = self.c
        scale = torch.tensor([c.s_scale, c.e_scale, c.v_scale, c.a_scale],
                             dtype=x.dtype, device=x.device)
        return x / scale

    def traj(self, x: torch.Tensor) -> torch.Tensor:
        """ (…, T, 2) = (Δs, e_lat) """
        c = self.c
        scale = torch.tensor([c.s_scale, c.e_scale], dtype=x.dtype, device=x.device)
        return x / scale

    def denorm_traj(self, x: torch.Tensor) -> torch.Tensor:
        c = self.c
        scale = torch.tensor([c.s_scale, c.e_scale], dtype=x.dtype, device=x.device)
        return x * scale


# ============================================================
# 1. Reaction model — MLP + positional encoding
# ============================================================
class ReactionModel(nn.Module):
    """
    forward 입력 (모두 정규화된 텐서, batch 차원 B)
        z        : (B, belief_dim)      belief에서 뽑은 성향 가설 1개
        opp_ctx  : (B, 4)               상대의 현재 상태
        tau_ego  : (B, T, 2)            ego 후보 궤적 (ego 현재 위치 기준 상대좌표)
        past_pred: (B, T, 2) or None    (optional) 직전 스텝에서 예측했던 상대 궤적
    출력
        (B, T, 2)                       residual 궤적 (정규화 상태)
    """

    def __init__(self, cfg: PredConfig, belief_dim: int = 2):
        super().__init__()
        self.cfg = cfg
        self.T = cfg.horizon
        self.belief_dim = belief_dim

        in_dim = belief_dim + cfg.opp_ctx_dim + self.T * 2
        if cfg.use_past_pred:
            self.past_enc = nn.Sequential(
                nn.Linear(self.T * 2, cfg.past_pred_dim), nn.ReLU()
            )
            in_dim += cfg.past_pred_dim
        else:
            self.past_enc = None

        #* (a) context encoder — 시간에 무관한 '조건' 전체를 한 벡터로 압축
        self.ctx_enc = nn.Sequential(
            nn.Linear(in_dim, cfg.ctx_hidden), nn.ReLU(),
            nn.Linear(cfg.ctx_hidden, cfg.ctx_hidden), nn.ReLU(),
        )

        #* (b) positional encoding — "지금이 몇 번째 스텝인가"를 학습 가능한 embedding으로 주입
        #  이게 없으면 모든 스텝이 같은 입력을 받아 똑같은 값을 뱉는다.
        self.pos_emb = nn.Embedding(self.T, cfg.pos_dim)

        #* (c) per-step decoder — [ctx, pos, 그 시점의 ego 위치] -> (Δs_res, e_lat)
        self.dec = nn.Sequential(
            nn.Linear(cfg.ctx_hidden + cfg.pos_dim + 2, cfg.dec_hidden), nn.ReLU(),
            nn.Linear(cfg.dec_hidden, cfg.dec_hidden), nn.ReLU(),
            nn.Linear(cfg.dec_hidden, 2),
        )

    def forward(self,
                z: torch.Tensor,
                opp_ctx: torch.Tensor,
                tau_ego: torch.Tensor,
                past_pred: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = tau_ego.shape
        assert T == self.T, f"horizon mismatch: got {T}, expected {self.T}"

        feats = [z, opp_ctx, tau_ego.reshape(B, -1)]
        if self.past_enc is not None:
            if past_pred is None:
                past_pred = torch.zeros_like(tau_ego)
            feats.append(self.past_enc(past_pred.reshape(B, -1)))

        ctx = self.ctx_enc(torch.cat(feats, dim=-1))          # (B, H)

        idx = torch.arange(T, device=tau_ego.device)
        pos = self.pos_emb(idx).unsqueeze(0).expand(B, -1, -1)  # (B, T, pos_dim)
        ctx_t = ctx.unsqueeze(1).expand(-1, T, -1)              # (B, T, H)

        dec_in = torch.cat([ctx_t, pos, tau_ego], dim=-1)       # (B, T, H+pos+2)
        return self.dec(dec_in)                                 # (B, T, 2) residual


# ============================================================
# 2. Prediction — belief 샘플링 + J개 후보 순회를 감싸는 래퍼
# ============================================================
class Prediction(nn.Module):
    def __init__(self, cfg: PredConfig = None, belief_dim: int = 2,
                 norm_cfg: NormConfig = None):
        super().__init__()
        self.cfg = cfg or PredConfig()
        self.K = self.cfg.K
        self.T = self.cfg.horizon
        self.dt = self.cfg.dt
        self.model = ReactionModel(self.cfg, belief_dim=belief_dim)
        self.norm = Normalizer(norm_cfg)

    # --------------------------------------------------------
    # 학습용: 이미 텐서로 준비된 배치를 그대로 받는다 (K개 샘플 평균/최소 loss)
    # --------------------------------------------------------
    def loss(self, belief, opp_ctx, tau_ego, target_res, K: int = None):
        """
        belief     : Normal, batch (B, belief_dim)
        opp_ctx    : (B, 4)     정규화됨
        tau_ego    : (B, T, 2)  정규화됨
        target_res : (B, T, 2)  정규화된 residual 정답 (등속 기준선 대비)
        """
        K = K or self.K
        losses = []
        for _ in range(K):
            z = belief.rsample()                       # ★ 다양성의 유일한 출처 (No Noise)
            pred = self.model(z, opp_ctx, tau_ego)
            losses.append(((pred - target_res) ** 2).mean(dim=(1, 2)))  # (B,)
        L = torch.stack(losses, dim=0)                 # (K, B)
        #* wta(winner-takes-all): K개 중 가장 잘 맞춘 갈래만 학습 → 갈래가 서로 다른 모드를 잡도록 유도
        #  기본은 평균. 지금은 z가 belief 사후에서 오므로 평균으로도 z→궤적 대응이 학습된다.
        return (L.min(dim=0).values.mean() if self.cfg.wta else L.mean())

    # --------------------------------------------------------
    # 배포(deployment)용: numpy 후보 리스트를 받아 (J, K, T, 2) 절대좌표로 돌려준다
    # --------------------------------------------------------
    @torch.no_grad()
    def predict(self,
                belief,
                candidates: List[np.ndarray],
                ego_state,
                opp_state) -> np.ndarray:
        """
        candidates : list of (T,2) 절대좌표 (Generation 출력)
        return     : (J, K, T, 2) 절대좌표 상대 반응 궤적
        """
        J = len(candidates)
        if J == 0:
            return np.zeros((0, self.K, self.T, 2), dtype=np.float32)

        # --- 입력 조립 (물리단위 → 상대좌표 → 정규화)
        ctx_np = np.array([opp_state.s - ego_state.s, opp_state.e_lat,
                           opp_state.v, opp_state.a], dtype=np.float32)
        tau_np = np.stack([np.stack([τ[:, 0] - ego_state.s, τ[:, 1]], axis=1)
                           for τ in candidates]).astype(np.float32)     # (J, T, 2)

        opp_ctx = self.norm.opp_ctx(torch.from_numpy(ctx_np)).unsqueeze(0).expand(J, -1)
        tau_ego = self.norm.traj(torch.from_numpy(tau_np))

        mu, sigma = belief.mean, belief.stddev
        if mu.dim() == 2:              # (1, belief_dim) → (belief_dim,)
            mu, sigma = mu[0], sigma[0]

        out = torch.empty(J, self.K, self.T, 2)
        for k in range(self.K):
            #* K개 갈래 = belief에서 뽑은 K개의 서로 다른 성향 가설. 그 외 어떤 노이즈도 없다.
            z = (mu + sigma * torch.randn_like(sigma)).unsqueeze(0).expand(J, -1)
            res = self.model(z, opp_ctx, tau_ego)                        # (J, T, 2) 정규화 residual
            out[:, k] = self.norm.denorm_traj(res)

        # --- residual → 절대좌표 (등속 기준선 복원)
        base_s = opp_state.s + opp_state.v * self.dt * np.arange(self.T, dtype=np.float32)
        base = torch.from_numpy(np.stack([base_s, np.zeros(self.T, dtype=np.float32)], axis=1))
        out = out + base.view(1, 1, self.T, 2)
        return out.numpy()


# ============================================================
# 3. 데이터 변환 유틸 — collect ↔ train 사이의 좌표 규약을 한 곳에 모아둔다
# ============================================================
def ego_future_relative(ego_s: np.ndarray, ego_e: np.ndarray, t: int, T: int) -> np.ndarray:
    """ 실제로 실행된 ego 궤적을 Generation 후보와 같은 규약(현재 s 기준 상대)으로 자른다. k=0이 현재. """
    return np.stack([ego_s[t:t + T] - ego_s[t], ego_e[t:t + T]], axis=1).astype(np.float32)


def opp_future_residual(opp_s: np.ndarray, opp_e: np.ndarray, opp_v: np.ndarray,
                        t: int, T: int, dt: float) -> np.ndarray:
    """ 상대의 실제 미래 궤적을 '등속 기준선 대비 잔차'로 변환 (= 학습 타깃) """
    k = np.arange(T, dtype=np.float32)
    base_s = opp_s[t] + opp_v[t] * dt * k
    return np.stack([opp_s[t:t + T] - base_s, opp_e[t:t + T]], axis=1).astype(np.float32)


def residual_to_absolute(res: np.ndarray, opp_s: float, opp_v: float, dt: float) -> np.ndarray:
    """ (T,2) residual → (T,2) 절대좌표. predict()가 내부에서 하는 것과 동일한 복원식. """
    T = res.shape[0]
    k = np.arange(T, dtype=np.float32)
    out = res.copy()
    out[:, 0] = out[:, 0] + opp_s + opp_v * dt * k
    return out