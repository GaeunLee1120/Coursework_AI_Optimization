"""
E7. 학습 -- Representation + AuxThetaHead(둘 다 E2) + MDNPredictor(E5) 동시 학습

total_loss = lambda_pred * MDN_NLL(mu,sigma,w ; target)
           + lambda_sup  * MSE(theta_hat ; theta_norm)

두 loss의 역할
--------------
  MDN NLL : 주 loss. 예측값(mu,sigma,w)을 상대의 '실제 관측 궤적'과 비교.
            gradient가 Prediction -> z_O, h_t -> encoder로 흐른다.
            h_t는 자기 정답이 없는 중간 표현이라 이 경로로만 학습된다.
  aux MSE : 보조 loss. z_O에서 뽑은 theta_hat을 'theta_norm'과 비교.
            예측 경로(forward)에는 없고 학습 경로(backward)에만 있다.
            없으면 z_O가 조용히 h_t의 중복 사본이 되어도 알아차릴 수 없다
            (NLL은 운동학·맥락 정보만으로도 내려가므로).

!! lambda_sup은 두 항의 크기가 달라 직관으로 못 정한다.
   NLL은 T*2=36차원 합이라 ~50, MSE는 4차원 정규화값이라 ~0.4.
   두 항을 따로 로깅하고 aux 항이 total의 5~20%가 되도록 맞춘다.

!! 분할은 반드시 에피소드 단위 (SplitConfig)
   스텝 단위로 자르면 같은 theta가 train/val 양쪽에 나타나 encoder가 일반화
   대신 그 theta를 암기한다 (정보 누수).
   추가로 block_gain의 특정 구간을 held-out으로 빼서 "학습 중 본 적 없는
   성향에 일반화되는가"를 측정한다 -- continuous theta로 직행한 덕에 가능한 실험.
"""
from __future__ import annotations

import argparse
import os
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from source_codes.config import (
    InfoConfig, GenConfig, RepConfig, AuxConfig, PredConfig,
    OppConfig, SplitConfig, TrainConfig,
)
from source_codes.common.file_utils import create_dir, pickle_read, pickle_write
from source_codes.E2_representation import Representation, AuxThetaHead
from source_codes.E5_prediction import Prediction
from source_codes.metrics import probe_theta_correlation, trajectory_errors

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
CKPT_DIR = os.path.join(os.path.dirname(__file__), "ckpt")


# ============================================================
# 데이터셋
# ============================================================
class InteractionDataset(Dataset):
    """
    에피소드 레코드 리스트를 (H_t, tau_a, target, theta_norm) 평탄 샘플로 펼친다.

    theta_norm은 에피소드 단위 라벨이므로 그 에피소드의 모든 샘플이 공유한다
    (theta가 에피소드 내 불변이라는 전제의 직접적 결과).

    [gp-repo 출처] barcgp/common/utils/scenario_utils.py 의 SampleGenerator
      가져온 것 : 저장된 .pkl 롤아웃을 훑어 (입력, 출력) 샘플 리스트로 펼치는 구조.
      바꾼 것   : 원본은 __init__에서 3스텝마다 잘라 self.samples에 쌓고
                  nextSample()로 하나씩 꺼내는 커스텀 이터레이터였다.
                  우리는 torch Dataset으로 바꿔 DataLoader(shuffle/num_workers)를
                  쓰고, 샘플 절단은 이미 E6가 했으므로 여기서는 펼치기만 한다.
      미사용    : 원본의 elect_function(샘플 선별 훅)은 쓰지 않는다.
                  상호작용 구간 필터링을 하드 필터가 아니라 '평가 시 층화'로
                  다루기로 했으므로(metrics.interaction_stratified_probe)
                  학습에는 전 샘플을 쓴다.
    """

    def __init__(self, records: List[dict], norm: dict = None):
        self.items = []
        for r in records:
            for s in r["samples"]:
                self.items.append((s["H_t"], s["tau_a"], s["target"],
                                   r["theta_norm"], r["coarse"]))
        self.norm = norm     # {'H_mean','H_std','tau_mean','tau_std','y_mean','y_std'}

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        H, tau, y, th, coarse = self.items[i]
        H, tau, y = H.copy(), tau.copy(), y.copy()
        if self.norm is not None:
            H = (H - self.norm["H_mean"]) / self.norm["H_std"]
            tau = (tau - self.norm["tau_mean"]) / self.norm["tau_std"]
            y = (y - self.norm["y_mean"]) / self.norm["y_std"]
        return (torch.from_numpy(H).float(), torch.from_numpy(tau).float(),
                torch.from_numpy(y).float(), torch.from_numpy(th).float(),
                torch.tensor(coarse, dtype=torch.long))


def compute_norm_stats(records: List[dict]) -> dict:
    """
    입력/타깃 정규화 통계를 train split에서만 계산한다 (val에서 계산하면 누수).
    std가 0인 축(예: 직선 트랙의 kappa)은 1로 치환해 0으로 나누는 것을 막는다.

    [gp-repo 출처] barcgp/prediction/abstract_gp_controller.py 의
      GPController.pull_samples() 안의 정규화 블록을 그대로 가져왔다:
        means_x/stds_x, means_y/stds_y를 구하고 std==0인 축을 1로 치환,
        (x - mean)/std 로 표준화. (원본은 train/test를 한 배열에서 잘라
        holdout=150개를 앞에서 떼는 방식이었는데, 우리는 에피소드 단위
        분할로 바꿨다 -- 스텝 단위로 자르면 같은 theta가 양쪽에 새어든다)
    """
    H = np.concatenate([s["H_t"] for r in records for s in r["samples"]], axis=0)
    tau = np.concatenate([s["tau_a"] for r in records for s in r["samples"]], axis=0)
    y = np.concatenate([s["target"] for r in records for s in r["samples"]], axis=0)

    def ms(a):
        m, s = a.mean(axis=0), a.std(axis=0)
        s[s < 1e-6] = 1.0
        return m.astype(np.float32), s.astype(np.float32)

    Hm, Hs = ms(H); tm, ts = ms(tau); ym, ys = ms(y)
    return dict(H_mean=Hm, H_std=Hs, tau_mean=tm, tau_std=ts, y_mean=ym, y_std=ys)


def split_records(records: List[dict], cfg: SplitConfig, opp_cfg: OppConfig
                  ) -> Tuple[List[dict], List[dict], List[dict]]:
    """
    에피소드 단위 3분할: (train, val, heldout_theta)

    heldout: theta의 heldout_axis 값이 heldout_range 안에 드는 에피소드.
             학습/검증에서 완전히 제외하고 일반화 측정에만 쓴다.
    """
    axis = opp_cfg.theta_names.index(cfg.heldout_axis)
    lo, hi = cfg.heldout_range

    heldout, rest = [], []
    for r in records:
        v = float(r["theta_raw"][axis])
        (heldout if lo <= v <= hi else rest).append(r)

    rng = np.random.default_rng(cfg.seed)
    idx = rng.permutation(len(rest))
    n_val = int(round(len(rest) * cfg.val_frac))
    val = [rest[i] for i in idx[:n_val]]
    train = [rest[i] for i in idx[n_val:]]
    return train, val, heldout


# ============================================================
# 모델 묶음
# ============================================================
class Pipeline(nn.Module):
    """E2(encoder + aux head) + E5(MDN)를 하나로 묶어 optimizer/체크포인트를 단일화."""

    def __init__(self, rep_cfg: RepConfig, aux_cfg: AuxConfig, pred_cfg: PredConfig,
                 z_dim: int, T: int):
        super().__init__()
        self.rep = Representation(rep_cfg, z_dim=z_dim)
        self.aux = AuxThetaHead(aux_cfg, z_o_dim=rep_cfg.z_o_dim)
        self.pred = Prediction(pred_cfg, z_dim=rep_cfg.z_o_dim,
                               ctx_dim=rep_cfg.h_dim, T=T)

    def forward(self, H, tau):
        h_t, z_O = self.rep(H)                       # encoder
        theta_hat = self.aux(z_O)                    # 보조 (예측 경로 밖)
        mean, sigma, w = self.pred(z_O, h_t, tau)    # 예측
        return h_t, z_O, theta_hat, mean, sigma, w


# ============================================================
def run_epoch(model, loader, tr_cfg, device, optimizer=None):
    """
    한 epoch. optimizer가 None이면 평가 모드.

    [gp-repo 출처] barcgp/prediction/gp_controllers.py 의
      GPControllerApproximate.train() 학습 루프 골격:
        train/valid DataLoader -> minibatch -> zero_grad/backward/step ->
        epoch별 valid loss 누적 -> 개선 없으면 best 모델 보존 후 조기 종료.
      바꾼 것 : loss가 gpytorch VariationalELBO(mll) -> MDN mixture NLL + aux MSE.
                원본의 no_progress_epoch 카운터는 early_stop_patience로,
                best model 얕은 복사(copy.copy)는 state_dict 저장으로 대체.
      추가    : 두 loss 항을 따로 로깅한다 (lambda_sup 튜닝에 필수) +
                축별 theta MAE (z_O가 살아있는지 보는 경보기).

    returns: dict(총손실, NLL, MSE, 축별 MAE, z_O/theta 모음)
    """
    train = optimizer is not None
    model.train(train)

    tot = nll_s = mse_s = n = 0
    mae = np.zeros(4)
    zs, ths = [], []

    for H, tau, y, th, _ in loader:
        H, tau, y, th = H.to(device), tau.to(device), y.to(device), th.to(device)
        with torch.set_grad_enabled(train):
            _, z_O, theta_hat, mean, sigma, w = model(H, tau)
            nll = model.pred.nll_loss(mean, sigma, w, y)
            mse = model.aux.loss(theta_hat, th)
            loss = tr_cfg.lambda_pred * nll + tr_cfg.lambda_sup * mse

        if train:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tr_cfg.grad_clip)
            optimizer.step()

        b = H.shape[0]
        tot += loss.item() * b; nll_s += nll.item() * b; mse_s += mse.item() * b; n += b
        mae += model.aux.per_axis_error(theta_hat, th).cpu().numpy() * b
        if not train:
            zs.append(z_O.detach().cpu().numpy()); ths.append(th.cpu().numpy())

    out = dict(loss=tot / n, nll=nll_s / n, mse=mse_s / n, mae=mae / n)
    if zs:
        out["z_O"] = np.concatenate(zs); out["theta"] = np.concatenate(ths)
    return out


# ============================================================
def main():
    tr_c, sp_c, opp_c = TrainConfig(), SplitConfig(), OppConfig()
    info_c, gen_c = InfoConfig(), GenConfig()

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default=os.path.join(DATA_DIR, "episodes.pkl"))
    ap.add_argument("--out", type=str, default=CKPT_DIR)
    ap.add_argument("--epochs", type=int, default=tr_c.epochs)
    ap.add_argument("--batch_size", type=int, default=tr_c.batch_size)
    ap.add_argument("--lr", type=float, default=tr_c.lr)
    ap.add_argument("--lambda_sup", type=float, default=tr_c.lambda_sup)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tr_c.epochs, tr_c.batch_size, tr_c.lr, tr_c.lambda_sup = \
        args.epochs, args.batch_size, args.lr, args.lambda_sup

    torch.manual_seed(tr_c.seed); np.random.seed(tr_c.seed)
    create_dir(args.out)
    device = torch.device(args.device)

    # ---- 데이터 ----
    records = pickle_read(args.data)
    train_r, val_r, held_r = split_records(records, sp_c, opp_c)
    norm = compute_norm_stats(train_r)          # train에서만 계산 (누수 방지)
    pickle_write(norm, os.path.join(args.out, "norm_stats.pkl"))

    ds = {k: InteractionDataset(v, norm) for k, v in
          dict(train=train_r, val=val_r, heldout=held_r).items()}
    dl = {k: DataLoader(v, batch_size=tr_c.batch_size, shuffle=(k == "train"),
                        num_workers=tr_c.num_workers, drop_last=False)
          for k, v in ds.items() if len(v) > 0}

    print(f"[E7] 에피소드 train/val/heldout = {len(train_r)}/{len(val_r)}/{len(held_r)}")
    print(f"     샘플     train/val/heldout = {len(ds['train'])}/{len(ds['val'])}/{len(ds['heldout'])}")
    print(f"     heldout 축 = {sp_c.heldout_axis} in {sp_c.heldout_range}")

    # ---- 모델 ----
    model = Pipeline(RepConfig(), AuxConfig(), PredConfig(),
                     z_dim=info_c.z_dim, T=gen_c.horizon).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tr_c.lr, weight_decay=tr_c.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=tr_c.lr_patience)

    best, bad = np.inf, 0
    for ep in range(tr_c.epochs):
        tr = run_epoch(model, dl["train"], tr_c, device, opt)
        va = run_epoch(model, dl["val"], tr_c, device)
        sched.step(va["loss"])

        # aux 항의 상대적 크기. 분모에 total을 쓰면 NLL이 음수로 내려가
        # total이 0을 지날 때 폭발한다 (NLL은 밀도의 로그라 음수가 될 수 있다).
        # 두 항의 절대값 합을 분모로 써서 lambda_sup 튜닝 지표로만 쓴다.
        aux_term = tr_c.lambda_sup * tr["mse"]
        pred_term = tr_c.lambda_pred * abs(tr["nll"])
        aux_share = aux_term / max(aux_term + pred_term, 1e-9) * 100
        print(f"ep {ep:3d} | train {tr['loss']:8.3f} (nll {tr['nll']:7.3f} mse {tr['mse']:.4f}, "
              f"aux {aux_share:4.1f}%) | val {va['loss']:8.3f} (nll {va['nll']:7.3f}) | "
              f"MAE {np.round(va['mae'], 3)}")

        if va["loss"] < best - 1e-4:
            best, bad = va["loss"], 0
            torch.save(dict(model=model.state_dict(), epoch=ep, val_loss=best),
                       os.path.join(args.out, "best.pt"))
        else:
            bad += 1
            if bad >= tr_c.early_stop_patience:
                print(f"[E7] early stop @ ep {ep} (best val {best:.3f})")
                break

    # ---- 진단 ----
    ckpt = torch.load(os.path.join(args.out, "best.pt"), weights_only=True)
    model.load_state_dict(ckpt["model"])
    print("\n[진단] z_O가 실제로 theta 정보를 담았는가 (축별 상관)")
    for name in ("val", "heldout"):
        if name not in dl:
            continue
        r = run_epoch(model, dl[name], tr_c, device)
        corr = probe_theta_correlation(r["z_O"], r["theta"])
        print(f"  {name:8s} nll {r['nll']:7.3f} | " +
              " ".join(f"{n}={c:+.3f}" for n, c in zip(opp_c.theta_names, corr)))
    print("  v_target 상관이 높고 block_gain이 낮으면 -> 속도로만 맞히고 상호작용은 못 읽는 상태")


if __name__ == "__main__":
    main()
