"""
run_sim.py — 시뮬레이션 루프

세 가지 모드:
  1) --mode vis     : 트랙 + Generation 후보 + (체크포인트 있으면) Prediction 오버레이 실시간 시각화
  2) --mode collect : 여러 에피소드를 돌려 Inference/Prediction 학습용 데이터셋을 .npz로 저장
  3) --mode predict : 학습된 체크포인트를 불러와 배포(deployment) 추론 — 예측 vs 실제를 정지 그림 4장으로 저장

파이프라인 위치
  Info → Rep → (Inference | Generation) → Prediction → [Decision] → [Action]
                                                          ↑ 아직 없음(MARL-PPO 예정).
                                                            그 자리는 env.pick_candidate_placeholder가 임시로 메운다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from config import SimConfig, TrackConfig, GenConfig, InfoConfig, PredConfig, InferConfig
from env import RacingEnv, pick_candidate_placeholder, personality_from_name
from models import FrameworkV0
from prediction import ego_future_relative, opp_future_residual


# ============================================================
# 공통 1스텝: 프레임워크 forward → ego 행동 결정
# ============================================================
def rollout_step(fw: FrameworkV0, env: RacingEnv, obs, dt: float,
                 with_prediction=False, force_idx: int = None):
    """
    return (h_t, belief, candidates, opp_pred, τ_sel, sel_idx, a_ego, e_lat_target, H_t)
    force_idx : 후보 인덱스를 강제로 지정 (collect 모드의 exploration용)
    """
    h_t, belief, candidates, opp_pred = fw.step(
        obs["ego_state"], obs["opp_state"], env.track,
        obs["a_ego_prev"], obs["kappa"],
        with_prediction=with_prediction,
    )
    H_t = fw.history.get_H().copy()        # push 이후 = 이번 스텝의 입력 H_t (M, 7)

    #* [6] Decision 자리 — 지금은 휴리스틱 placeholder (MARL-PPO가 들어올 자리)
    if force_idx is not None and candidates:
        sel_idx = int(force_idx) % len(candidates)
        τ_sel = candidates[sel_idx]
    else:
        τ_sel, sel_idx = pick_candidate_placeholder(
            candidates, obs["ego_state"], obs["opp_state"], dt)

    #* [7] Action 자리 — 선택된 궤적의 첫 구간을 (a, e_lat_target) 명령으로 변환
    if τ_sel is None:
        a_ego, e_lat_target = 0.0, obs["ego_state"].e_lat   # 후보가 하나도 없으면 현상 유지
    else:
        v_next = (τ_sel[1, 0] - τ_sel[0, 0]) / dt
        a_ego = (v_next - obs["ego_state"].v) / dt
        e_lat_target = float(τ_sel[-1, 1])                  # 궤적의 종단 횡목표

    return h_t, belief, candidates, opp_pred, τ_sel, sel_idx, a_ego, e_lat_target, H_t


# ============================================================
# 모드 1: 시각화
# ============================================================
def run_vis(opp_name, personality, seed, max_steps, ckpt):
    from visualization import Visualizer   # matplotlib은 vis 모드에서만 로드

    sim_cfg = SimConfig(seed=seed)
    if max_steps is not None:
        sim_cfg.max_steps = max_steps

    env = RacingEnv(sim_cfg=sim_cfg, track_cfg=TrackConfig())
    fw = FrameworkV0()

    use_pred = False
    if ckpt and Path(ckpt).exists():
        fw.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
        fw.eval()
        use_pred = True
        print(f"[vis] loaded checkpoint {ckpt} → Prediction 오버레이 ON")

    p = personality if personality is not None else (
        personality_from_name(opp_name) if opp_name else None)
    obs = env.reset(opp_personality=p, seed=seed)

    viz = Visualizer(env.track,
                     show_generation=True,
                     show_prediction=use_pred,
                     show_decision=True)

    print(f"[vis] opponent personality = {env.opp_personality} (~{env.opp_type})")

    with torch.no_grad():
        done = False
        while not done:
            (_, belief, candidates, opp_pred, τ_sel, sel_idx,
             a_ego, e_lat_target, _) = rollout_step(fw, env, obs, sim_cfg.dt,
                                                    with_prediction=use_pred)

            #* 선택된 후보에 대한 K개 갈래만 그린다 (J개 전부 그리면 화면이 덮인다)
            pred_k = None
            if opp_pred is not None and sel_idx is not None and len(opp_pred) > 0:
                pred_k = opp_pred[sel_idx]           # (K, T, 2)

            mu = belief.mean.detach().numpy().reshape(-1)
            sg = belief.stddev.detach().numpy().reshape(-1)
            viz.draw_frame(
                obs["ego_state"], obs["opp_state"],
                candidates=candidates,
                opp_predictions=pred_k,
                τ_selected=τ_sel,
                selected_idx=sel_idx,
                title=(f"t={env.t:3d}  p_true=({env.opp_personality[0]:.2f},{env.opp_personality[1]:.2f})  "
                       f"cand={len(candidates)}/15  "
                       f"v_ego={obs['ego_state'].v:.1f}  "
                       f"gap={env.track.delta_s(obs['ego_state'].s, obs['opp_state'].s):+.1f}m  "
                       f"belief μ=({mu[0]:+.2f},{mu[1]:+.2f}) σ=({sg[0]:.2f},{sg[1]:.2f})"),
            )

            obs, done, info = env.step(a_ego, e_lat_target)
            if info["collision"]:
                print(f"[vis] collision at t={env.t}")

    print("[vis] done. 창을 닫으면 종료됩니다.")
    import matplotlib.pyplot as plt
    plt.show()


# ============================================================
# 모드 2: 데이터 수집 — Inference + Prediction 학습용
#   저장 항목
#     H         (N, M, 7)  : Representation 입력
#     y_next    (N, 4)     : 상대의 다음 관측 (Inference recon target)
#     opp_ctx   (N, 4)     : 시점 t의 상대 상태 (Δs, e_lat, v, a) — Prediction 시작조건
#     tau_ego   (N, T, 2)  : 시점 t부터 '실제로 실행된' ego 미래 궤적 (현재 s 기준 상대좌표)
#     opp_res   (N, T, 2)  : 상대의 실제 미래 궤적 (등속 기준선 대비 잔차) ← Prediction 타깃
#     p         (N, 2)     : 상대 성향 연속 벡터 (학습엔 안 씀. 평가/진단용)
#
#   ★ 왜 tau_ego가 '실행된 궤적' 하나뿐인가
#     환경에서는 ego가 실제로 간 길에 대한 상대 반응만 관측된다. 후보 15개 각각에 대한
#     반사실(counterfactual) 반응은 존재하지 않는다. 그래서 학습은 (실행된 ego 궤적 → 상대 반응)
#     한 쌍으로 하고, 배포 때 그 함수를 후보 J개에 각각 적용해 (J,K,T,2)를 만든다.
#     "ego 궤적을 조건으로 받는 함수"를 배우는 것이 핵심이고, 후보별 적용은 그 함수의 일반화다.
# ============================================================
def run_collect(n_episodes: int, seed: int, out_path: str, horizon: int = None,
                explore: bool = True, explore_hold: int = 15):
    gen_cfg, pred_cfg = GenConfig(), PredConfig()
    T = horizon or pred_cfg.horizon
    assert T == gen_cfg.horizon, "PredConfig.horizon 과 GenConfig.horizon 은 같아야 한다"

    sim_cfg = SimConfig(seed=seed)
    env = RacingEnv(sim_cfg=sim_cfg, track_cfg=TrackConfig())
    fw = FrameworkV0()

    H_all, y_all, ctx_all, tau_all, res_all, p_all, ep_all = [], [], [], [], [], [], []

    with torch.no_grad():
        for ep in range(n_episodes):
            #* ★ 성향을 3개 중에서 고르지 않고 [0,1]^2 에서 연속 샘플링한다.
            #  Inference가 배워야 할 것이 '3분류'가 아니라 '연속 인자 회귀'가 되도록.
            p = np.random.default_rng(seed + 10_000 + ep).uniform(0.0, 1.0, size=2).astype(np.float32)
            obs = env.reset(opp_personality=p, seed=seed + ep)
            fw.history = type(fw.history)(InfoConfig())   # 에피소드마다 히스토리 초기화

            H_ep, y_ep = [], []
            ego_s, ego_e, opp_s, opp_e, opp_v = [], [], [], [], []

            #* ★ Exploration — placeholder 정책만 쓰면 ego가 중앙선에 붙박이라
            #  상대의 blocking(횡방향 성향)이 아예 자극되지 않는다. 그러면 데이터에
            #  p_block 정보가 없어서 belief도 Prediction도 그 축을 못 배운다.
            #  그래서 수집 때는 후보를 explore_hold 스텝마다 무작위로 바꿔 잡아
            #  ego가 좌우로 움직이게 만든다 (temporally-correlated exploration).
            ex_rng = np.random.default_rng(seed + 20_000 + ep)
            force_idx, hold = None, 0

            done = False
            while not done:
                if explore:
                    if hold <= 0:
                        force_idx = int(ex_rng.integers(0, len(gen_cfg.lateral_offsets)
                                                        * len(gen_cfg.speed_ratios)))
                        hold = explore_hold
                    hold -= 1
                #* 시점 t의 상태를 먼저 기록 (미래 윈도우를 잘라내기 위해)
                ego_s.append(obs["ego_state"].s); ego_e.append(obs["ego_state"].e_lat)
                opp_s.append(obs["opp_state"].s); opp_e.append(obs["opp_state"].e_lat)
                opp_v.append(obs["opp_state"].v)

                (_, _, _, _, _, _, a_ego, e_lat_target, H_t) = rollout_step(
                    fw, env, obs, sim_cfg.dt, with_prediction=False,
                    force_idx=force_idx if explore else None)

                ctx_all.append(np.array([obs["opp_state"].s - obs["ego_state"].s,
                                         obs["opp_state"].e_lat,
                                         obs["opp_state"].v,
                                         obs["opp_state"].a], dtype=np.float32))
                H_ep.append(H_t)

                obs, done, info = env.step(a_ego, e_lat_target)
                #* H_t(현재까지의 히스토리) → y(스텝 진행 후 상대 관측). 시점이 어긋나면 안 됨.
                y_ep.append(env.opp_next_obs())

            #* 에피소드 끝난 뒤 미래 윈도우(T스텝)를 잘라낸다. 뒤쪽 T-1개 스텝은 버린다.
            ego_s = np.asarray(ego_s, np.float32); ego_e = np.asarray(ego_e, np.float32)
            opp_s = np.asarray(opp_s, np.float32); opp_e = np.asarray(opp_e, np.float32)
            opp_v = np.asarray(opp_v, np.float32)
            n = len(ego_s)
            keep = max(0, n - T + 1)

            base = len(H_all)
            for t in range(keep):
                tau_all.append(ego_future_relative(ego_s, ego_e, t, T))
                res_all.append(opp_future_residual(opp_s, opp_e, opp_v, t, T, sim_cfg.dt))
                H_all.append(H_ep[t]); y_all.append(y_ep[t])
                p_all.append(p); ep_all.append(ep)
            del ctx_all[base + keep:]      # 버려진 스텝의 ctx도 같이 잘라낸다

            print(f"[collect] ep {ep:3d}  p=({p[0]:.2f},{p[1]:.2f})  steps={n:3d}  "
                  f"kept={keep:3d}  collision={info['collision']}")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        H=np.asarray(H_all, np.float32),
        y=np.asarray(y_all, np.float32),
        opp_ctx=np.asarray(ctx_all, np.float32),
        tau_ego=np.asarray(tau_all, np.float32),
        opp_res=np.asarray(res_all, np.float32),
        p=np.asarray(p_all, np.float32),
        episode=np.asarray(ep_all, np.int64),
        horizon=np.int64(T), dt=np.float32(sim_cfg.dt),
    )
    print(f"\n[collect] saved {out}  N={len(H_all)}  "
          f"H={np.asarray(H_all).shape}  tau_ego={np.asarray(tau_all).shape}  "
          f"opp_res={np.asarray(res_all).shape}")


# ============================================================
# 모드 3: 배포 추론 + 정지 그림 저장 (Decision/Action 없이 Predictor까지만 검증)
# ============================================================
def run_predict(ckpt, opp_name, personality, seed, steps, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sim_cfg = SimConfig(seed=seed)
    env = RacingEnv(sim_cfg=sim_cfg, track_cfg=TrackConfig())
    fw = FrameworkV0()
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    fw.load_state_dict(sd["model"])
    fw.eval()

    p = personality if personality is not None else (
        personality_from_name(opp_name) if opp_name else None)
    obs = env.reset(opp_personality=p, seed=seed)
    T = fw.pred.T
    print(f"[predict] true personality = {env.opp_personality}")

    mu_hist, sg_hist, err_hist = [], [], []
    snap = None
    opp_s_log, opp_e_log = [], []

    with torch.no_grad():
        for t in range(steps):
            (_, belief, candidates, opp_pred, τ_sel, sel_idx,
             a_ego, e_lat_target, _) = rollout_step(fw, env, obs, sim_cfg.dt,
                                                    with_prediction=True)
            mu_hist.append(belief.mean.numpy().reshape(-1))
            sg_hist.append(belief.stddev.numpy().reshape(-1))
            opp_s_log.append(obs["opp_state"].s); opp_e_log.append(obs["opp_state"].e_lat)

            #* 중간 지점의 한 프레임을 스냅샷으로 잡아 "예측 K개 vs 실제 미래"를 비교한다
            if t == steps // 2 and opp_pred is not None and sel_idx is not None:
                snap = dict(t=t, pred=opp_pred[sel_idx].copy(), tau=τ_sel.copy(),
                            ego=obs["ego_state"], opp=obs["opp_state"])

            obs, done, info = env.step(a_ego, e_lat_target)
            if done:
                break

    mu_hist = np.array(mu_hist); sg_hist = np.array(sg_hist)
    opp_s_log = np.array(opp_s_log); opp_e_log = np.array(opp_e_log)

    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    # (1) 스냅샷: 예측 K갈래 vs 실제 미래
    if snap is not None:
        t0 = snap["t"]
        gt = np.stack([opp_s_log[t0:t0 + T], opp_e_log[t0:t0 + T]], axis=1)
        for k in range(snap["pred"].shape[0]):
            ax[0, 0].plot(snap["pred"][k, :, 0], snap["pred"][k, :, 1],
                          color="orange", alpha=0.55, lw=1.2,
                          label="opp pred (K)" if k == 0 else None)
        m = snap["pred"].mean(axis=0)
        ax[0, 0].plot(m[:, 0], m[:, 1], color="darkorange", lw=2.4, label="pred mean")
        ax[0, 0].plot(gt[:, 0], gt[:, 1], "r-", lw=2.4, label="opp actual")
        ax[0, 0].plot(snap["tau"][:, 0], snap["tau"][:, 1], "g--", lw=2, label="ego (selected)")
        ax[0, 0].set_title(f"t={t0}: opponent reaction  K={snap['pred'].shape[0]}")
        ax[0, 0].set_xlabel("s [m]"); ax[0, 0].set_ylabel("e_lat [m]")
        ax[0, 0].legend(fontsize=8); ax[0, 0].grid(alpha=.3)

        err = np.linalg.norm(m[:len(gt)] - gt, axis=1)
        ax[1, 1].plot(err, color="purple", lw=2)
        ax[1, 1].set_title("prediction error (mean vs actual)")
        ax[1, 1].set_xlabel("step ahead"); ax[1, 1].set_ylabel("L2 error [m]")
        ax[1, 1].grid(alpha=.3)

    # (2) belief 시계열
    for d, name in enumerate(["dim0", "dim1"]):
        ax[0, 1].plot(mu_hist[:, d], lw=1.8, label=f"μ {name}")
        ax[0, 1].fill_between(np.arange(len(mu_hist)),
                              mu_hist[:, d] - sg_hist[:, d],
                              mu_hist[:, d] + sg_hist[:, d], alpha=.15)
    ax[0, 1].set_title("belief over time  (μ ± σ)")
    ax[0, 1].set_xlabel("t"); ax[0, 1].legend(fontsize=8); ax[0, 1].grid(alpha=.3)

    # (3) belief 평면 위 궤적 vs 실제 성향
    ax[1, 0].plot(mu_hist[:, 0], mu_hist[:, 1], "-o", ms=2, lw=.8,
                  color="tab:blue", label="belief mu path")
    ax[1, 0].scatter(*env.opp_personality, s=140, marker="*", color="green",
                     zorder=5, label="true personality")
    ax[1, 0].set_title("belief latent plane")
    ax[1, 0].set_xlabel("belief dim0"); ax[1, 0].set_ylabel("belief dim1")
    ax[1, 0].legend(fontsize=8); ax[1, 0].grid(alpha=.3)

    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    print(f"[predict] saved {out_png}")


# ============================================================
def _parse_personality(s):
    if s is None:
        return None
    a, b = s.split(",")
    return np.array([float(a), float(b)], dtype=np.float32)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["vis", "collect", "predict"], default="vis")
    p.add_argument("--opp", default=None,
                   help="preset 이름: conservative | neutral | aggressive | blocker (생략 시 랜덤)")
    p.add_argument("--p", dest="personality", default=None,
                   help="연속 성향 직접 지정: 예 --p 0.9,0.8  (--opp 보다 우선)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None, help="vis 모드 최대 스텝")
    p.add_argument("--episodes", type=int, default=30, help="collect 모드 에피소드 수")
    p.add_argument("--no-explore", action="store_true",
                   help="collect 시 ego 무작위 탐색을 끈다 (기본은 켬 — 횡방향 데이터 확보용)")
    p.add_argument("--out", default="data/dataset.npz")
    p.add_argument("--ckpt", default="ckpt/predictor.pt")
    p.add_argument("--out-png", default="figs/predictor.png")
    args = p.parse_args()

    pers = _parse_personality(args.personality)

    if args.mode == "vis":
        run_vis(args.opp, pers, args.seed, args.steps, args.ckpt)
    elif args.mode == "collect":
        run_collect(args.episodes, args.seed, args.out, explore=not args.no_explore)
    else:
        run_predict(args.ckpt, args.opp, pers, args.seed, args.steps or 200, args.out_png)