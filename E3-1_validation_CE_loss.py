"""
1단계 검증: Prediction 없이 Representation + Inference만 떼어내서
CE Loss로 실제로 학습(=belief가 성향을 맞추도록 수렴)이 되는지 확인.

방법: 라벨(성향)과 상관된 패턴을 일부러 심어놓은 synthetic H_t를 만들고,
그것만으로 수백 step 반복 학습(overfit)시켜본다.
- loss가 0 근처로 떨어지고 accuracy가 1.0에 가까워지면 -> 배선(shape, gradient 흐름) 정상
- 안 떨어지면 -> Representation/Inference 코드나 optimizer 설정에 버그가 있다는 뜻
  (데이터가 일부러 아주 쉬운 신호라서 "데이터가 부족해서"는 핑계가 안 됨)
"""

import torch
import torch.nn.functional as F

from config import InferConfig, RepConfig
from E2_representation import Representation
from E3_inference import Inference


M = 10          # history 길이 (InfoConfig.M과 동일)
Z_DIM = 7       # HistoryBuffer 한 행의 차원 (Δs, e_lat_opp, e_lat_ego, v_opp, v_ego, a_ego_prev, kappa)
N_CLASSES = 3   # aggressive / defensive / neutral
N_SAMPLES = 30  # overfit 테스트용으로 일부러 작게


def make_synthetic_dataset(n_samples=N_SAMPLES, m=M, z_dim=Z_DIM, n_classes=N_CLASSES, seed=0):
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, n_classes, (n_samples,), generator=g)
    H = torch.randn(n_samples, m, z_dim, generator=g) * 0.1

    # 클래스별로 다른 offset을 심어서 '분간 가능한 신호'를 강제로 만들어줌
    offsets = torch.tensor([-1.0, 0.0, 1.0])          # (3,)
    H += offsets[labels].view(n_samples, 1, 1)         # (n_samples, m, z_dim)에 broadcast
    return H, labels


def main():
    torch.manual_seed(0)

    rep_cfg = RepConfig()
    representation = Representation(rep_cfg, z_dim=Z_DIM)
    inference = Inference(InferConfig(n_classes=N_CLASSES), z_o_dim=rep_cfg.z_o_dim)

    H, labels = make_synthetic_dataset()

    params = list(representation.parameters()) + list(inference.parameters())
    optimizer = torch.optim.Adam(params, lr=1e-2)

    for step in range(300):
        optimizer.zero_grad()
        _, z_O = representation(H)
        belief, logits = inference(z_O)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

        if step % 50 == 0 or step == 299:
            acc = (logits.argmax(dim=-1) == labels).float().mean().item()
            print(f"step {step:4d} | loss {loss.item():.4f} | acc {acc:.2f}")


if __name__ == "__main__":
    main()
