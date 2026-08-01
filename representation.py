import torch
import torch.nn as nn

# encoder : GRU -> h_t, z_O (Learning independent representation)
# h_t : scene (상대 정체성 + ego_state + track) / z_O: opponent type (상대 행동 예측용)
# hidden dimension: 64, h_dim: 32, z_o_dim: 16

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