import torch
import torch.nn as nn
import torch.nn.functional as F

from config import InferConfig

# Goal : Forward pass (matrix multiplication + softmax)
# Method : Linear
# Input : z_O (16)
# Output : belief = [p_aggressive, p_conservative, p_neutral]

class Inference(nn.Module):
    def __init__(self, cfg: InferConfig, z_o_dim=16):
        super().__init__()
        self.cfg = cfg
        self.fc = nn.Linear(z_o_dim, cfg.n_classes)
        # 처음에는 random weight로 시작함.
        # training 과정에서 weight를 gradient의 반대 방향으로 (loss가 줄어드는 방향) 이동시키면 (반복) weight가 점점 수렴함
        # = z_o를 보고 실제 성향을 잘 맞추는 방향으로 수렴함 (=학습됐다)
        # fc = fully connected Layer = every input node is connected to every output node
        # = Linear Layer = Linear Transformation = Matrix Multiplication + Bias Addition 
        # => y = Wx + b : W는 "입력 각 차원이 각 출력에 얼마나 영향을 주는지(기울기)"를 학습하고, b는 "입력과 무관하게 출력 전체를 얼마나 오프셋 시킬지(절편)"를 학습

    # Forward pass (matrix multiplication + softmax)
    def forward(self, z_O):
        logits = self.fc(z_O)                # (batch, 3), CE Loss용 raw score(예측값과 실제값의 차이를 재는데 필요한 raw score) : ex = [1.2, 0.5, -0.3] -> softmax -> [0.7, 0.2, 0.1]
        belief = F.softmax(logits, dim=-1)    # (batch, 3) ex = [0.7, 0.2, 0.1] 각 성향 별 확률
        return belief, logits   # belief -> decision module에 들어가서 payoff 계산에 쓰임, logits -> CE Loss 계산에 쓰임