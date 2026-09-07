import torch
import torch.nn as nn

from config import RepConfig
# Goal1 : Learn a compact representation of the scene information 
# Goal2 : To make representation of the scene information, we use GRU to encode the history buffer H_t into a latent vector z_O
# Input : H_t (M, 7) = [Δs, e_lat_opp, e_lat_ego, v_opp, v_ego, a_ego_prev, kappa] for t-M+1 ~ t
# Output : h_t (32), z_O (16)
# z_0 is the latent vector that represents the scene information, which is used as input to the policy network to make decisions
# h_t is the hidden state of the GRU, which is used to make predictions about the future states of the ego vehicle and the opponent vehicle
# 여기서 h는 decision module에 필요한 것인데, z_o 만으로는 상대가 aggressive다는 정보는 있지만, 지금 코너 진입 직전이라 aggressive한 상대가 특히 위험하다는 맥락은 없다. 
# 그래서 상대가 누구인지 추론하는 데만 쓰이도록 좁혀진 통로인 z_o말고도 지금 이 순간의 주행 맥락을 담은 h는 (ex: 지금 코너 진입 중인지, 직선구간인지, 내가 앞서 있는지 뒤에 있는지) 
# 같은 belief라도 상황에 따라 같은 후보의 payoff가 달라질 수 있어서 h가 필요함. 

# 현재 method : GRU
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