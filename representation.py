import torch
import torch.nn as nn

from config import RepConfig
# 그냥 그대로 쓸까...?

#* [Encoder] GRU -> h_t, z_O (Learning independent representation), 목적 : 가변 길이 sequence -> fixed 크기 벡터
# GRU (Gated Recurrent Unit)은 sequence data를 처리하는 RNN의 일종으로, 코드에서는 Sequence(H_t, 각 step 7차원)를
# 입력받아 마지막 hidden state(h_n)로 압축한 뒤, 이걸 두 개의 head(h_t, z_0)로 나누어 표현을 학습한다.
# 매 timestep마다 update gate와 reset gate 두 개로 '과거 정보를 얼마나 유지할지 / 새 입력을 얼마나 반영할지'를 조절하면서 hidden state를 갱신한다. 
# LSTM처럼 별도의 cell state없이 hidden state 하나로 장기 의존성을 다루기 때문에 구조가 더 가볍다.

# [Encoder Head] h_t : scene (상대 정체성 + ego_state + track) / z_O: opponent type (상대 행동 예측용)
# [Encoder Dimension] hidden dimension(GRU가 각 타임스텝마다 유지·갱신하는 내부 상태 벡터): 64, h_dim: 32, z_o_dim: 16

class Representation(nn.Module):
    def __init__(self, cfg: RepConfig, z_dim=7):
        super().__init__()
        self.gru = nn.GRU(input_size=z_dim, hidden_size=cfg.gru_hidden, batch_first=True)
        self.head_context = nn.Linear(cfg.gru_hidden, cfg.h_dim)
        self.head_identity = nn.Linear(cfg.gru_hidden, cfg.z_o_dim)

    def forward(self, H_t):  # H_t: (batch, M, 7)
        _, h_n = self.gru(H_t)          # h_n: (1, batch, 64)
        gru_out = h_n.squeeze(0)         # (batch, 64)
        h_t = self.head_context(gru_out)   # (batch, 32)
        z_O = self.head_identity(gru_out)  # (batch, 16)
        return h_t, z_O