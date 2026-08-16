"""
train.py — "완성 수준" 학습 스크립트 (사용자 제공 레시피 반영).

sanity_check.py/predictor_viz.py는 "기능이 도는가"를 빠르게 보는 용도로 그대로 두고,
이 파일이 실제 규모로 데이터를 모으고 representation+inference+prediction을 학습시키는
본 학습 스크립트다.

데이터 수집
    n_episodes, max_steps  : CLI로 조절 (기본 800 / 400)
    p ~ U[0,1]^2            : 상대 성향 (env.reset이 opp_personality 안 주면 알아서 이렇게 뽑음)
    opp_s0 ~ U[2, 15]        : 초기 gap 랜덤화
    ego_policy 랜덤 믹스     : 40% 랜덤 candidate / 40% 휴리스틱(중앙선+충돌회피) / 20% 공격적(최대 진행량)
    저장은 에피소드 단위 → train/val 분할도 에피소드 단위 (스텝 단위로 자르면 정보 누수)

학습
    train/val = 80/20 (에피소드 단위), batch_size, lr, weight_decay, epochs, early stopping,
    ReduceLROnPlateau, lambda_sup/beta epoch 스케줄 — 전부 CLI로 조절 가능 (기본값은 스크린샷 레시피)
"""
import argparse
import os
import time

import numpy as np
import torch

from config import (InfoConfig, RepConfig, InferConfig, GenConfig, PredConfig,
                     SimConfig, TrackConfig)
from env import RacingEnv, pick_candidate_placeholder
from information import HistoryBuffer
from representation import Representation
from inference import Inference
from generation import Generation
from prediction import Prediction

HORIZON = GenConfig().horizon


def parse_args():
    p = argparse.ArgumentParser()
    # 데이터 수집
    p.add_argument("--episodes", type=int, default=800)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--track-shape", type=str, default="oval", choices=["oval", "straight"])
    p.add_argument("--val-ratio", type=float, default=0.2)
    # 학습
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--early-stopping-patience", type=int, default=15)
    p.add_argument("--lr-patience", type=int, default=7)
    p.add_argument("--lr-factor", type=float, default=0.5)
    p.add_argument("--beta-target", type=float, default=0.05)
    p.add_argument("--beta-warmup-epochs", type=int, default=20)
    p.add_argument("--lambda-sup", type=float, default=0.5)
    p.add_argument("--lambda-sup-hold-epochs", type=int, default=30)
    p.add_argument("--lambda-sup-anneal-epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt", type=str, default="checkpoints/predictor_best.pt")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


# ============================================================
# ego 정책 믹스 — Decision이 없으므로 데이터 다양성 확보용 임시 정책 3종
# ============================================================
def _candidate_to_action(tau: np.ndarray, ego_state, dt: float):
    v_target = (tau[1, 0] - tau[0, 0]) / dt
    a_cmd = (v_target - ego_state.v) / dt
    e_target = tau[1, 1]
    return float(a_cmd), float(e_target)


def _pick_aggressive(candidates):
    idx = max(range(len(candidates)), key=lambda i: candidates[i][-1, 0] - candidates[i][0, 0])
    return candidates[idx]


def ego_action(policy_type: str, candidates, ego_state, opp_state, dt: float, rng: np.random.Generator):
    if not candidates:
        return 0.0, ego_state.e_lat
    if policy_type == "random":
        tau = candidates[rng.integers(len(candidates))]
    elif policy_type == "heuristic":
        tau, _ = pick_candidate_placeholder(candidates, ego_state, opp_state, dt)
    elif policy_type == "aggressive":
        tau = _pick_aggressive(candidates)
    else:
        raise ValueError(policy_type)
    return _candidate_to_action(tau, ego_state, dt)


# ============================================================
# 데이터 수집 — 에피소드 단위로 (H, ctx, tau_ego, tau_opp, p) 윈도우를 모은다
# ============================================================
def collect_episodes(n_episodes: int, max_steps: int, track_cfg: TrackConfig, seed: int = 0):
    env = RacingEnv(SimConfig(max_steps=max_steps), track_cfg=track_cfg)
    gen = Generation(GenConfig())
    rng = np.random.default_rng(seed)
    policy_types = ["random", "heuristic", "aggressive"]
    policy_probs = [0.4, 0.4, 0.2]

    episodes = []
    for ep in range(n_episodes):
        p_true = rng.uniform(0.0, 1.0, size=2).astype(np.float32)
        opp_s0 = float(rng.uniform(2.0, 15.0))
        policy_type = rng.choice(policy_types, p=policy_probs)

        obs = env.reset(opp_personality=p_true, opp_s0=opp_s0)
        history = HistoryBuffer(InfoConfig(), env.track)

        ego_s, ego_e, opp_s, opp_e, H_list, ctx_list = [], [], [], [], [], []
        for t in range(env.cfg.max_steps):
            history.push(obs["ego_state"], obs["opp_state"], obs["a_ego_prev"], obs["kappa"])
            e, o = obs["ego_state"], obs["opp_state"]
            H_list.append(history.get())
            ego_s.append(e.s); ego_e.append(e.e_lat)
            opp_s.append(o.s); opp_e.append(o.e_lat)
            ctx_list.append([env.track.delta_s(e.s, o.s), o.e_lat, o.v, o.a])

            cands = gen.generate(e, o, env.track)
            a_cmd, e_target = ego_action(policy_type, cands, e, o, env.cfg.dt, rng)
            obs, done, info = env.step(a_cmd, e_target)
            if done:
                break

        n = len(ego_s)
        if n <= HORIZON:
            continue
        ego_s_a, ego_e_a = np.array(ego_s), np.array(ego_e)
        opp_s_a, opp_e_a = np.array(opp_s), np.array(opp_e)

        H_win, ctx_win, tau_ego_win, tau_opp_win = [], [], [], []
        for t in range(n - HORIZON):
            H_win.append(H_list[t])
            ctx_win.append(ctx_list[t])
            tau_ego_win.append(np.stack([ego_s_a[t:t + HORIZON], ego_e_a[t:t + HORIZON]], axis=1))
            tau_opp_win.append(np.stack([opp_s_a[t:t + HORIZON] - ego_s_a[t], opp_e_a[t:t + HORIZON]], axis=1))

        episodes.append(dict(
            H=np.array(H_win, dtype=np.float32),
            ctx=np.array(ctx_win, dtype=np.float32),
            tau_ego=np.array(tau_ego_win, dtype=np.float32),
            tau_opp=np.array(tau_opp_win, dtype=np.float32),
            p=np.tile(p_true, (len(H_win), 1)).astype(np.float32),
        ))

        if (ep + 1) % 100 == 0:
            print(f"  [collect] {ep + 1}/{n_episodes} episodes")

    return episodes


def split_episodes(episodes, val_ratio: float, seed: int):
    idx = np.random.default_rng(seed).permutation(len(episodes))
    n_val = max(1, int(len(episodes) * val_ratio))
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return [episodes[i] for i in train_idx], [episodes[i] for i in val_idx]


def concat_to_tensors(eps, device):
    keys = ["H", "ctx", "tau_ego", "tau_opp", "p"]
    arrs = {k: np.concatenate([e[k] for e in eps], axis=0) for k in keys}
    return {k: torch.from_numpy(v).to(device) for k, v in arrs.items()}


# ============================================================
# lambda_sup / beta epoch 스케줄
# ============================================================
def lambda_sup_schedule(epoch, peak, hold_epochs, anneal_epochs):
    if epoch < hold_epochs:
        return peak
    if epoch < hold_epochs + anneal_epochs:
        return peak * (1.0 - (epoch - hold_epochs) / anneal_epochs)
    return 0.0


def beta_schedule(epoch, target, warmup_epochs):
    if warmup_epochs <= 0 or epoch >= warmup_epochs:
        return target
    return target * (epoch / warmup_epochs)


# ============================================================
# 한 epoch (train 또는 val) 실행
# ============================================================
def run_epoch(rep, infer, pred, data, batch_size, opt, lam, beta, train_mode: bool):
    N = data["H"].shape[0]
    device = data["H"].device
    idx_all = torch.randperm(N, device=device) if train_mode else torch.arange(N, device=device)
    sums = {"loss": 0.0, "recon": 0.0, "kl": 0.0, "sup": 0.0}
    n_batches = 0

    for start in range(0, N, batch_size):
        idx = idx_all[start:start + batch_size]
        H_b, ctx_b = data["H"][idx], data["ctx"][idx]
        tau_ego_b, tau_opp_b, p_b = data["tau_ego"][idx], data["tau_opp"][idx], data["p"][idx]

        with torch.set_grad_enabled(train_mode):
            h, z_O = rep(H_b)
            mu, logvar = infer.encode(z_O)
            z_samples = infer.reparameterize(mu, logvar, K=pred.cfg.K)
            tau_opp_pred = pred(z_samples, ctx_b, tau_ego_b)

            target = tau_opp_b.unsqueeze(1).expand(-1, pred.cfg.K, -1, -1)
            recon = ((tau_opp_pred - target) ** 2).mean()
            kl = infer.kl_loss(mu, logvar)
            sup = ((mu - p_b) ** 2).mean()
            loss = recon + beta * kl + lam * sup

        if train_mode:
            opt.zero_grad()
            loss.backward()
            opt.step()

        sums["loss"] += loss.item(); sums["recon"] += recon.item()
        sums["kl"] += kl.item(); sums["sup"] += sup.item()
        n_batches += 1

    return {k: v / n_batches for k, v in sums.items()}


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    track_cfg = TrackConfig(shape=args.track_shape)
    print(f"[data] collecting {args.episodes} episodes (max_steps={args.max_steps}, "
          f"track={args.track_shape}) ...")
    t0 = time.time()
    episodes = collect_episodes(args.episodes, args.max_steps, track_cfg, seed=args.seed)
    print(f"[data] {len(episodes)} usable episodes collected in {time.time() - t0:.1f}s")

    device = torch.device(args.device)
    print(f"[device] {device}")

    train_eps, val_eps = split_episodes(episodes, args.val_ratio, seed=args.seed)
    train_data = concat_to_tensors(train_eps, device)
    val_data = concat_to_tensors(val_eps, device)
    print(f"[data] train windows={train_data['H'].shape[0]}  val windows={val_data['H'].shape[0]}")

    rep_cfg, infer_cfg, pred_cfg = RepConfig(), InferConfig(beta=args.beta_target), PredConfig()
    rep = Representation(rep_cfg, z_dim=InfoConfig().z_dim).to(device)
    infer = Inference(infer_cfg, z_o_dim=rep_cfg.z_o_dim).to(device)
    pred = Prediction(pred_cfg, belief_dim=infer_cfg.belief_dim).to(device)

    opt = torch.optim.Adam(list(rep.parameters()) + list(infer.parameters()) + list(pred.parameters()),
                            lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", patience=args.lr_patience, factor=args.lr_factor)

    os.makedirs(os.path.dirname(args.ckpt) or ".", exist_ok=True)
    best_val = float("inf")
    patience_left = args.early_stopping_patience

    for epoch in range(args.epochs):
        lam = lambda_sup_schedule(epoch, args.lambda_sup, args.lambda_sup_hold_epochs,
                                   args.lambda_sup_anneal_epochs)
        beta = beta_schedule(epoch, args.beta_target, args.beta_warmup_epochs)

        rep.train(); infer.train(); pred.train()
        tr = run_epoch(rep, infer, pred, train_data, args.batch_size, opt, lam, beta, train_mode=True)

        rep.eval(); infer.eval(); pred.eval()
        with torch.no_grad():
            va = run_epoch(rep, infer, pred, val_data, args.batch_size, opt, lam, beta, train_mode=False)

        scheduler.step(va["loss"])
        cur_lr = opt.param_groups[0]["lr"]

        print(f"[epoch {epoch:3d}] lambda_sup={lam:.3f} beta={beta:.4f} lr={cur_lr:.1e} | "
              f"train loss={tr['loss']:.4f} (recon={tr['recon']:.4f} kl={tr['kl']:.4f} sup={tr['sup']:.4f}) | "
              f"val loss={va['loss']:.4f} (recon={va['recon']:.4f} kl={va['kl']:.4f} sup={va['sup']:.4f})")

        if va["loss"] < best_val - 1e-5:
            best_val = va["loss"]
            patience_left = args.early_stopping_patience
            torch.save({"rep": rep.state_dict(), "infer": infer.state_dict(), "pred": pred.state_dict(),
                        "epoch": epoch, "val_loss": best_val, "args": vars(args)}, args.ckpt)
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"[early stop] val loss 개선 없음 ({args.early_stopping_patience} epoch), "
                      f"epoch {epoch}에서 중단")
                break

    print(f"[done] best val loss={best_val:.4f}, checkpoint: {args.ckpt}")


if __name__ == "__main__":
    main()
