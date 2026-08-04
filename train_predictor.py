"""
train_predictor.py — Predictor(= Representation + Inference + Prediction) 학습

2단계로 나눈다.
  Stage A : Representation + Inference   (VAE, recon target = 상대의 다음 관측 4차원)
  Stage B : Prediction (ReactionModel)   ← Stage A를 freeze 하고 그 belief를 조건으로 학습

왜 나누는가
  belief와 반응궤적을 한 번에 학습하면, Prediction의 gradient가 belief를 "예측하기 편한 값"으로
  끌고 가버려서 belief가 성향과 무관해질 수 있다(posterior collapse의 사촌).
  단계를 끊으면 belief는 순수하게 '상대를 설명하는 잠재변수'로 남고,
  Prediction은 그 위에 얹히는 함수가 된다. 나중에 end-to-end fine-tune 하려면 --joint 로 켜면 된다.

사용
  python run_sim.py --mode collect --episodes 60 --out data/dataset.npz
  python train_predictor.py --data data/dataset.npz --epochs-a 30 --epochs-b 60
  python run_sim.py --mode predict --ckpt ckpt/predictor.pt --p 0.9,0.8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader

from config import InferConfig, PredConfig, NormConfig
from models import FrameworkV0
from prediction import Normalizer


def load_dataset(path, batch_size, norm: Normalizer):
    d = np.load(path)
    H       = torch.from_numpy(d["H"]).float()          # (N, M, 7)
    y       = torch.from_numpy(d["y"]).float()          # (N, 4)
    opp_ctx = torch.from_numpy(d["opp_ctx"]).float()    # (N, 4)
    tau     = torch.from_numpy(d["tau_ego"]).float()    # (N, T, 2)
    res     = torch.from_numpy(d["opp_res"]).float()    # (N, T, 2)
    p       = torch.from_numpy(d["p"]).float()          # (N, 2)

    #* 모든 입출력을 같은 스케일로 정규화한다.
    #  y(=Inference의 recon target)도 정규화해야 recon loss가 O(1)이 되고,
    #  그래야 beta(KL)와 lambda_sup 같은 가중치가 의도한 크기로 작동한다.
    #  (정규화 안 하면 recon≈30이라 KL·sup 항이 사실상 무시된다.)
    y         = norm.opp_ctx(y)
    opp_ctx_n = norm.opp_ctx(opp_ctx)
    tau_n     = norm.traj(tau)
    res_n     = norm.traj(res)

    ds = TensorDataset(H, y, opp_ctx_n, tau_n, res_n, p)
    n_val = max(1, int(0.1 * len(ds)))
    n_tr = len(ds) - n_val
    tr, va = torch.utils.data.random_split(ds, [n_tr, n_val],
                                           generator=torch.Generator().manual_seed(0))
    return (DataLoader(tr, batch_size=batch_size, shuffle=True),
            DataLoader(va, batch_size=batch_size),
            int(d["horizon"]), float(d["dt"]))


# ============================================================
# Stage A — Representation + Inference
# ============================================================
def train_stage_a(fw, tr, va, epochs, lr):
    opt = torch.optim.Adam(list(fw.rep.parameters()) + list(fw.infer.parameters()), lr=lr)
    for ep in range(epochs):
        fw.rep.train(); fw.infer.train()
        tot = 0.0
        for H, y, _, _, _, p in tr:
            _, z_O = fw.rep(H)
            belief = fw.infer(z_O)
            loss = fw.infer.loss(belief, z_O, y, personality_gt=p)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(H)

        fw.rep.eval(); fw.infer.eval()
        with torch.no_grad():
            vtot, corr = 0.0, []
            for H, y, _, _, _, p in va:
                _, z_O = fw.rep(H)
                belief = fw.infer(z_O)
                vtot += fw.infer.loss(belief, z_O, y, personality_gt=p).item() * len(H)
                corr.append((belief.mean, p))
        mu = torch.cat([c[0] for c in corr]); pp = torch.cat([c[1] for c in corr])
        #* 진단: belief 축이 실제 성향과 얼마나 상관있나 (unsupervised라 축은 회전/뒤집힐 수 있음)
        r = [[_corr(mu[:, i], pp[:, j]) for j in range(pp.shape[1])] for i in range(mu.shape[1])]
        print(f"[A] ep {ep:3d}  train {tot/len(tr.dataset):.4f}  val {vtot/len(va.dataset):.4f}  "
              f"|corr(belief,p)| = {np.abs(np.array(r)).round(2).tolist()}")


def _corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    denom = (a.norm() * b.norm()).clamp_min(1e-8)
    return float((a @ b) / denom)


# ============================================================
# Stage B — Prediction (ReactionModel)
# ============================================================
def train_stage_b(fw, tr, va, epochs, lr, joint=False):
    params = list(fw.pred.parameters())
    if joint:
        params += list(fw.rep.parameters()) + list(fw.infer.parameters())
    opt = torch.optim.Adam(params, lr=lr)

    for ep in range(epochs):
        fw.pred.train()
        tot = 0.0
        for H, y, ctx, tau, res, p in tr:
            if joint:
                _, z_O = fw.rep(H); belief = fw.infer(z_O)
            else:
                with torch.no_grad():
                    _, z_O = fw.rep(H); belief = fw.infer(z_O)
            loss = fw.pred.loss(belief, ctx, tau, res)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(H)

        fw.pred.eval()
        with torch.no_grad():
            vtot, ade = 0.0, 0.0
            for H, y, ctx, tau, res, p in va:
                _, z_O = fw.rep(H); belief = fw.infer(z_O)
                vtot += fw.pred.loss(belief, ctx, tau, res).item() * len(H)
                #* ADE(average displacement error): K개 평균 궤적과 정답의 평균 거리 [m]
                pred = torch.stack([fw.pred.model(belief.rsample(), ctx, tau)
                                    for _ in range(fw.pred.K)]).mean(0)
                d = fw.pred.norm.denorm_traj(pred - res)
                ade += d.norm(dim=-1).mean(dim=-1).sum().item()
        print(f"[B] ep {ep:3d}  train {tot/len(tr.dataset):.5f}  "
              f"val {vtot/len(va.dataset):.5f}  ADE {ade/len(va.dataset):.3f} m")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dataset.npz")
    ap.add_argument("--ckpt", default="ckpt/predictor.pt")
    ap.add_argument("--epochs-a", type=int, default=30)
    ap.add_argument("--epochs-b", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lambda-sup", type=float, default=0.0,
                    help=">0 이면 belief.mean을 실제 성향에 정렬 (해석/디버깅용, 기본 off)")
    ap.add_argument("--joint", action="store_true", help="Stage B에서 Inference까지 같이 fine-tune")
    args = ap.parse_args()

    infer_cfg = InferConfig(lambda_sup=args.lambda_sup)
    pred_cfg = PredConfig()
    fw = FrameworkV0(pred_cfg=pred_cfg, infer_cfg=infer_cfg)

    norm = Normalizer(NormConfig())
    tr, va, T, dt = load_dataset(args.data, args.batch, norm)
    assert T == pred_cfg.horizon, f"dataset horizon {T} != PredConfig.horizon {pred_cfg.horizon}"
    print(f"[data] train {len(tr.dataset)}  val {len(va.dataset)}  T={T}  dt={dt}")

    print("\n===== Stage A: Representation + Inference =====")
    train_stage_a(fw, tr, va, args.epochs_a, args.lr)

    print("\n===== Stage B: Prediction (ReactionModel) =====")
    train_stage_b(fw, tr, va, args.epochs_b, args.lr, joint=args.joint)

    out = Path(args.ckpt); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": fw.state_dict(),
                "infer_cfg": infer_cfg, "pred_cfg": pred_cfg}, out)
    print(f"\n[save] {out}")