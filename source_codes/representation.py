# V2 NOTE: This original backbone is reused. Two output heads alone do not
# identify/disentangle policy vs context. AuxThetaHead is optional; PPO neural
# weights have no ground-truth theta regression labels. See the design document.
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

if TYPE_CHECKING:
    from source_codes.config import RepConfig, AuxConfig

# ============================================================
# E2. Representation (= Encoder)
# ------------------------------------------------------------
# Goal  : 과거 M스텝 EV-OV 상호작용으로부터 두 벡터를 뽑는다
# Input : H_t (B, M, 9)
#         = [Δs, e_lat_opp, e_lat_ego, v_opp, v_ego, a_ego_prev, kappa0, kappa1, kappa2]
#           (마지막 행 = 현재 EV/OV 상태)
# Output: h_t (B, h_dim)   주행 맥락   -> E5 Prediction + E8 Decision
#         z_O (B, z_o_dim) 상대 정책   -> E5 Prediction (+ E3 aux head)
#
# ------------------------------------------------------------
# 세 축은 독립된 선택이다:
#   1) 아키텍처      : GRU / TCN  <- 이 파일에서 교체 (cfg.encoder)
#   2) 잠재변수 형식 : deterministic (z_O가 곧 벡터 그 자체.
#                      stochastic(VIB)으로 가려면 head 폭 2배 + 샘플링 1줄 + KL 1항)
#   3) 목적함수      : aux MSE + MDN NLL  <- z_O의 "의미"를 결정하는 것은 이쪽
#
# !! 아키텍처가 보장하는 것은 "z_O는 H_t의 어떤 함수다"까지뿐이다.
#    초기화 직후 z_O는 무의미한 난수이고, 그것을 "상대 정책"으로 만드는 것은
#    loss가 주는 gradient 압력이다.
#
# !! 두 head는 출력 차원만 다른 구조적으로 동일한 Linear이다.
#    분화되는 유일한 이유는 "어느 head에 어느 loss가 붙는가"다.
#      z_O -> aux MSE(theta) + MDN NLL
#      h_t -> MDN NLL + Decision
#    h_t는 자기 정답이 없는 중간 표현이라 직접 loss를 붙이지 않는다. 대신
#    E5를 거쳐 NLL의 gradient를 받는다. 어디에도 연결하지 않으면 난수로 남는다.
# ============================================================


class CausalTCN(nn.Module):
    """
    Causal dilated 1-D conv stack.

    causal = 시점 t의 출력이 t 이후를 보지 않는다 (좌측만 padding).
    온라인 추론과 학습의 정보 범위가 동일해야 하므로 필수.

    receptive field = 1 + (kernel-1) * sum(dilations)
                    = 1 + 2*(1+2+4) = 15  (> M=10)
    이 값이 "상대를 식별하는 데 몇 스텝을 봐야 하는가"에 해당하고,
    명시적 하이퍼파라미터라 ablation을 걸 수 있다 (GRU는 이 값이 암묵적).
    """

    def __init__(self, in_dim: int, channels: int, kernel: int, dilations):
        super().__init__()
        self.kernel = kernel
        self.dilations = tuple(dilations)

        convs, projs = [], []
        c_in = in_dim
        for d in self.dilations:
            convs.append(nn.Conv1d(c_in, channels, kernel_size=kernel, dilation=d))
            # residual connection용 1x1 projection (채널 수가 바뀌는 첫 층에만 필요)
            projs.append(nn.Conv1d(c_in, channels, kernel_size=1) if c_in != channels else nn.Identity())
            c_in = channels
        self.convs = nn.ModuleList(convs)
        self.projs = nn.ModuleList(projs)
        self.out_dim = channels

    @property
    def receptive_field(self) -> int:
        return 1 + (self.kernel - 1) * sum(self.dilations)

    def forward(self, x):  # x: (B, M, in_dim)
        h = x.transpose(1, 2)  # (B, in_dim, M) -- Conv1d는 (B, C, L)
        for conv, proj in zip(self.convs, self.projs):
            pad = (self.kernel - 1) * conv.dilation[0]
            out = conv(F.pad(h, (pad, 0)))       # 좌측만 padding => causal, 길이 M 보존
            h = F.relu(out + proj(h))            # residual
        return h[:, :, -1]                        # (B, channels) 마지막 시점 = 현재까지의 요약


class Representation(nn.Module):
    def __init__(self, cfg: RepConfig, z_dim: int = 9):
        super().__init__()
        self.cfg = cfg
        self.z_dim = z_dim

        if cfg.encoder == "tcn":
            self.backbone = CausalTCN(z_dim, cfg.tcn_channels, cfg.tcn_kernel, cfg.tcn_dilations)
            trunk_dim = self.backbone.out_dim
        elif cfg.encoder == "gru":
            self.backbone = nn.GRU(input_size=z_dim, hidden_size=cfg.gru_hidden, batch_first=True)
            trunk_dim = cfg.gru_hidden
        else:
            raise ValueError(f"unknown encoder: {cfg.encoder!r} (expected 'tcn' or 'gru')")

        # 현재 상태(H_t의 마지막 행)를 head 직전에 직결
        feat_dim = trunk_dim + (z_dim if cfg.use_current_skip else 0)

        self.head_context = nn.Linear(feat_dim, cfg.h_dim)     # -> h_t
        self.head_identity = nn.Linear(feat_dim, cfg.z_o_dim)  # -> z_O

    def forward(self, H_t):
        """
        H_t : (B, M, z_dim)
        returns h_t (B, h_dim), z_O (B, z_o_dim)
        """
        if self.cfg.encoder == "tcn":
            trunk = self.backbone(H_t)                  # (B, trunk_dim)
        else:
            _, h_n = self.backbone(H_t)                 # h_n: (1, B, gru_hidden)
            trunk = h_n.squeeze(0)                      # (B, trunk_dim)

        if self.cfg.use_current_skip:
            trunk = torch.cat([trunk, H_t[:, -1, :]], dim=-1)

        h_t = self.head_context(trunk)
        z_O = self.head_identity(trunk)
        return h_t, z_O


# ============================================================
# AuxThetaHead -- z_O supervision 전용 보조 head
# ------------------------------------------------------------
# 이 파일에 함께 두는 이유: 예측 파이프라인의 독립 단계가 아니라
# "encoder를 학습시키는 장치"이기 때문이다. E5 예측기와 달리 추론 시점에
# 존재하지 않아도 되므로, 별도 모듈(구 E3)로 두면 단계처럼 보여 오해를 만든다.
#
# ------------------------------------------------------------
# !! 구 Inference 모듈(z_O -> belief 3-class softmax)은 삭제되었다.
#    belief를 쓰지 않기로 했으므로 -- E5가 자체 softmax head로 mixture weight를
#    만든다 -- 그 모듈은 존재 이유가 없다. E3-1_validation_CE_loss.py도 함께
#    삭제했다 (theta가 연속이 되어 CE 자체가 성립하지 않는다).
#
# 학습 시 별도 forward 가지로 계산되고, 그 loss가 backward로 encoder에 전달된다.
#    z_O -> theta_hat(4) --MSE--> theta_norm
#    V2 기본 설정은 aux loss=0이다. 알려진 scripted style label이 있을 때만 사용한다.
#    추론 시점에 이 head를 삭제해도 예측 파이프라인은 그대로 동작한다.
#    (반면 구 설계에서는 belief가 mixture weight였으므로 삭제하면 예측이 멈췄다)
#
# !! 분류(CE)가 아니라 회귀(MSE)인 이유
#    분류/회귀를 결정하는 것은 '라벨의 형태'이지 모델이 아니다.
#      theta를 discrete 3점에서 뽑음 -> 라벨 = type_idx (범주)  -> CE
#      theta를 연속 box에서 뽑음     -> 라벨 = theta_norm (실수) -> MSE
#    연속 theta를 구간으로 잘라 분류할 수도 있지만 정보를 버린다
#    (block_gain 0.44와 0.46이 다른 클래스가 되고 0.0과 0.44가 같은 클래스).
#
# ------------------------------------------------------------
# 남겨두는 이유 두 가지
#  1) 학습 신호 -- z_O에 "정책 정보를 담아라"는 gradient 압력을 준다.
#     이게 없으면 z_O는 MDN NLL만 받는데, NLL은 운동학·맥락 정보만으로도
#     내려가므로 z_O가 조용히 h_t의 중복 사본이 되어도 알아차릴 수 없다.
#  2) 진단(probe) -- z_O를 freeze(detach=True)하고 이 head만 학습시켜 축별
#     상관을 본다 (metrics.probe_theta_correlation):
#        z_O <-> v_target   높음 + block_gain 높음 -> 상호작용을 읽고 있다 (성공)
#        z_O <-> v_target   높음 + block_gain 낮음 -> 속도로만 맞히고 있다 (실패)
#        둘 다 낮음                                -> z_O가 죽었다
#
# !! 전제: H(theta) > 0. theta가 에피소드마다 뽑히는 변량이 아니면 이 head는
#    아무것도 배울 수 없다 -- 아키텍처 문제가 아니라 데이터에 정보가 없는
#    문제다 (I(z_O;theta) <= I(H_t;theta) <= H(theta)).
#
# Input  : z_O (B, z_o_dim)
# Output : theta_hat (B, 4)  -- [0,1] 정규화된 theta 추정
# ============================================================


class AuxThetaHead(nn.Module):
    def __init__(self, cfg: AuxConfig, z_o_dim: int = 8):
        super().__init__()
        self.cfg = cfg
        self.fc = nn.Linear(z_o_dim, cfg.theta_dim)

    def forward(self, z_O, detach: bool = False):
        """
        detach=True로 호출하면 z_O로 gradient가 흐르지 않는다.
          - 학습 중 aux loss로 쓸 때 : detach=False (z_O를 supervise)
          - probe로 진단할 때        : detach=True  (encoder freeze, head만 학습)
        """
        if detach:
            z_O = z_O.detach()
        return self.fc(z_O)                    # (B, 4) -- theta_norm 스케일

    def loss(self, theta_hat, theta_norm, reduction: str = "mean"):
        """
        theta_hat, theta_norm : (B, 4), 둘 다 [0,1] 정규화 스케일.

        정규화가 필수인 이유 -- 축마다 범위가 다르다(gap 0.5~2.0 vs v 2.0~4.0).
        원값으로 MSE를 쓰면 범위가 큰 축이 loss를 지배한다.
        """
        return F.mse_loss(theta_hat, theta_norm, reduction=reduction)

    @torch.no_grad()
    def per_axis_error(self, theta_hat, theta_norm):
        """축별 MAE (B,4) -> (4,). 어느 축이 식별 가능한지 보는 경보기."""
        return (theta_hat - theta_norm).abs().mean(dim=0)
