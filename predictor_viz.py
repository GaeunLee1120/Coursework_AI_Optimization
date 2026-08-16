"""
predictor_viz.py — Prediction 결과를 실제 트랙 위에 그려서 눈으로 확인한다.
sanity_check.py의 데이터 수집/학습 루프를 재사용하고, 학습된 모델로 한 시점을 골라
(ego 후보 궤적, 상대의 K개 예측 갈래, 상대의 실제 미래 궤적)을 겹쳐 그린다.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from config import InfoConfig, RepConfig, InferConfig, GenConfig, PredConfig, SimConfig
from env import RacingEnv
from information import HistoryBuffer
from representation import Representation
from inference import Inference
from generation import Generation
from prediction import Prediction
from visualization import Visualizer
from sanity_check import collect_dataset, HORIZON


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=30, help="데이터 수집용 에피소드 수")
    p.add_argument("--steps", type=int, default=400, help="학습 스텝 수")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--t0", type=int, default=40, help="시각화할 시점(episode step index)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="figs/prediction_check.png")
    return p.parse_args()


def train(rep, infer, pred, infer_cfg, pred_cfg, data, n_steps=400, batch_size=64, lr=1e-3):
    H_all, p_all, ctx_all, tau_ego_all, tau_opp_all = data
    H_t, p_t = torch.from_numpy(H_all), torch.from_numpy(p_all)
    ctx_t = torch.from_numpy(ctx_all)
    tau_ego_t, tau_opp_t = torch.from_numpy(tau_ego_all), torch.from_numpy(tau_opp_all)
    N = H_t.shape[0]

    opt = torch.optim.Adam(list(rep.parameters()) + list(infer.parameters()) + list(pred.parameters()), lr=lr)
    for step in range(n_steps):
        idx = torch.randint(0, N, (batch_size,))
        h, z_O = rep(H_t[idx])
        mu, logvar = infer.encode(z_O)
        z_samples = infer.reparameterize(mu, logvar, K=pred_cfg.K)
        tau_opp_pred = pred(z_samples, ctx_t[idx], tau_ego_t[idx])

        target = tau_opp_t[idx].unsqueeze(1).expand(-1, pred_cfg.K, -1, -1)
        recon = ((tau_opp_pred - target) ** 2).mean()
        kl = infer.kl_loss(mu, logvar)
        sup = ((mu - p_t[idx]) ** 2).mean()
        loss = recon + infer_cfg.beta * kl + infer_cfg.lambda_sup * sup

        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == n_steps - 1:
            print(f"  step {step:4d} loss={loss.item():.4f} recon={recon.item():.4f} "
                  f"kl={kl.item():.4f} sup={sup.item():.4f}")
    return loss.item()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    rep_cfg, infer_cfg, pred_cfg = RepConfig(), InferConfig(beta=0.05, lambda_sup=0.5), PredConfig()
    rep = Representation(rep_cfg, z_dim=InfoConfig().z_dim)
    infer = Inference(infer_cfg, z_o_dim=rep_cfg.z_o_dim)
    pred = Prediction(pred_cfg, belief_dim=infer_cfg.belief_dim)

    print(f"[data] collecting... (episodes={args.episodes})")
    data = collect_dataset(n_episodes=args.episodes)
    print(f"[train] representation+inference+prediction ... (steps={args.steps}, lr={args.lr})")
    train(rep, infer, pred, infer_cfg, pred_cfg, data,
          n_steps=args.steps, batch_size=args.batch_size, lr=args.lr)
    rep.eval(); infer.eval(); pred.eval()

    # ---- 시각화용 새 에피소드 (aggressive 상대로 고정: 성향이 뚜렷해서 보기 좋음) ----
    env = RacingEnv(SimConfig(max_steps=120))
    gen = Generation(GenConfig())
    obs = env.reset(opp_type="aggressive")

    obs_log, ego_s_log, ego_e_log, opp_s_log, opp_e_log = [], [], [], [], []
    for t in range(env.cfg.max_steps):
        obs_log.append(obs)
        e, o = obs["ego_state"], obs["opp_state"]
        ego_s_log.append(e.s); ego_e_log.append(e.e_lat)
        opp_s_log.append(o.s); opp_e_log.append(o.e_lat)
        obs, done, info = env.step(0.0, 0.0)
        if done:
            break

    t0 = args.t0
    assert t0 + HORIZON <= len(obs_log), "에피소드가 너무 짧음 (--t0을 줄이거나 max_steps를 늘리세요)"

    # t0까지의 실제 관측을 순서대로 다시 넣어서 그 시점의 H를 재현
    hist = HistoryBuffer(InfoConfig(), env.track)
    for k in range(t0 + 1):
        o_ = obs_log[k]
        hist.push(o_["ego_state"], o_["opp_state"], o_["a_ego_prev"], o_["kappa"])
    H0 = torch.from_numpy(hist.get()).unsqueeze(0).float()

    obs0 = obs_log[t0]
    ego0, opp0 = obs0["ego_state"], obs0["opp_state"]
    cands = gen.generate(ego0, opp0, env.track)
    j = len(cands) // 2  # 중간 후보 하나 골라서 시연 (v유지, 중앙 근처)
    tau_ego_vis = torch.from_numpy(cands[j]).unsqueeze(0).float()          # (1,18,2) 절대 s
    opp_ctx0 = torch.tensor([[env.track.delta_s(ego0.s, opp0.s), opp0.e_lat, opp0.v, opp0.a]],
                             dtype=torch.float32)

    with torch.no_grad():
        h0, z_O0 = rep(H0)
        mu0, logvar0 = infer.encode(z_O0)
        z_samples0 = infer.reparameterize(mu0, logvar0, K=pred_cfg.K)
        tau_opp_pred0 = pred(z_samples0, opp_ctx0, tau_ego_vis)[0].numpy()  # (K,18,2), s는 ego0.s 기준 상대

    tau_opp_pred_abs = tau_opp_pred0.copy()
    tau_opp_pred_abs[..., 0] += ego0.s   # 절대좌표 복원 (시각화용)

    opp_actual = np.stack([np.array(opp_s_log[t0:t0 + HORIZON]),
                            np.array(opp_e_log[t0:t0 + HORIZON])], axis=1)

    sigma0 = torch.exp(0.5 * logvar0)
    print(f"\n[belief] mu={mu0.numpy().round(3)}  sigma={sigma0.numpy().round(3)}  "
          f"p_true={env.opp_personality.round(3)}  (opp_type={env.opp_type})")

    err = np.linalg.norm(tau_opp_pred_abs.mean(axis=0) - opp_actual, axis=1)
    spread = tau_opp_pred_abs.std(axis=0)
    print(f"[predict] step-wise |pred_mean - actual| (앞 5 / 뒤 5 스텝): "
          f"{err[:5].round(3)} ... {err[-5:].round(3)}")
    print(f"[predict] K개 갈래 퍼짐(std, s방향) (앞 5 / 뒤 5 스텝): "
          f"{spread[:5, 0].round(3)} ... {spread[-5:, 0].round(3)}")

    # ---- 그리기 ----
    vis = Visualizer(env.track)
    vis.draw_frame(ego0, opp0, candidates=cands, selected_idx=j, tau_selected=cands[j],
                    title=f"t0={t0}, opp={env.opp_type}, p_true={env.opp_personality.round(2)}, "
                          f"belief_mu={mu0.numpy().round(2)}")
    for k in range(tau_opp_pred_abs.shape[0]):
        vis.vehicle.draw_trajectory(vis.ax, env.track, tau_opp_pred_abs[k],
                                     color='orange', linewidth=1.3, alpha=0.8,
                                     label='opp predicted (K branches)' if k == 0 else None)
    vis.vehicle.draw_trajectory(vis.ax, env.track, opp_actual,
                                 color='red', linestyle='--', linewidth=2.2,
                                 label='opp actual future')
    vis.ax.legend(loc='upper right', fontsize=8)
    vis.fig.savefig(args.out, dpi=150)
    print(f"\n[saved] {args.out}")


if __name__ == "__main__":
    main()
