"""
run_sim.py — 시뮬레이션 루프

두 가지 모드:
  1) --mode vis     : Generation 후보 궤적 + 트랙을 실시간 시각화 (지금 확인하려는 것)
  2) --mode collect : 여러 에피소드를 돌려 Inference 학습용 데이터셋을 .npz로 저장

파이프라인 위치
  Info → Rep → (Inference | Generation) → [Prediction] → [Decision] → [Action]
                                            ↑ 아직 없음. 그 자리는 env.pick_candidate_placeholder가 임시로 메운다.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from config import SimConfig, TrackConfig, GenConfig, InfoConfig
from env import RacingEnv, pick_candidate_placeholder
from models import FrameworkV0Partial


# ============================================================
# 공통 1스텝: 프레임워크 forward → ego 행동 결정
# ============================================================
def rollout_step(fw: FrameworkV0Partial, env: RacingEnv, obs, dt: float):
    """
    return (h_t, belief, candidates, τ_sel, sel_idx, a_ego, e_lat_target, H_t)
    """
    h_t, belief, candidates = fw.step(
        obs["ego_state"], obs["opp_state"], env.track,
        obs["a_ego_prev"], obs["kappa"],
    )
    H_t = fw.history.get_H().copy()        # push 이후 = 이번 스텝의 입력 H_t (M, 7)

    #* [5] Decision 자리 — 지금은 휴리스틱 placeholder
    τ_sel, sel_idx = pick_candidate_placeholder(
        candidates, obs["ego_state"], obs["opp_state"], dt)

    #* [6] Action 자리 — 선택된 궤적의 첫 구간을 (a, e_lat_target) 명령으로 변환
    if τ_sel is None:
        a_ego, e_lat_target = 0.0, obs["ego_state"].e_lat   # 후보가 하나도 없으면 현상 유지
    else:
        v_next = (τ_sel[1, 0] - τ_sel[0, 0]) / dt
        a_ego = (v_next - obs["ego_state"].v) / dt
        e_lat_target = float(τ_sel[-1, 1])                  # 궤적의 종단 횡목표

    return h_t, belief, candidates, τ_sel, sel_idx, a_ego, e_lat_target, H_t


# ============================================================
# 모드 1: 시각화
# ============================================================
def run_vis(opp_type: str | None, seed: int, max_steps: int | None):
    from visualization import Visualizer   # matplotlib은 vis 모드에서만 로드

    sim_cfg = SimConfig(seed=seed)
    if max_steps is not None:
        sim_cfg.max_steps = max_steps

    env = RacingEnv(sim_cfg=sim_cfg, track_cfg=TrackConfig())
    fw = FrameworkV0Partial()
    obs = env.reset(opp_type=opp_type, seed=seed)

    viz = Visualizer(env.track,
                     show_generation=True,
                     show_prediction=False,   # Prediction 생기면 True
                     show_decision=True)      # placeholder 선택 결과를 초록으로 표시

    print(f"[vis] opponent type = {env.opp_type}")

    with torch.no_grad():
        done = False
        while not done:
            (_, belief, candidates, τ_sel, sel_idx,
             a_ego, e_lat_target, _) = rollout_step(fw, env, obs, sim_cfg.dt)

            viz.draw_frame(
                obs["ego_state"], obs["opp_state"],
                candidates=candidates,
                τ_selected=τ_sel,
                selected_idx=sel_idx,
                title=(f"t={env.t:3d}  opp={env.opp_type}  "
                       f"cand={len(candidates)}/15  "
                       f"v_ego={obs['ego_state'].v:.1f}  gap={env.track.delta_s(obs['ego_state'].s, obs['opp_state'].s):+.1f}m  "
                       f"belief μ={belief.mean.item():+.2f} σ={belief.stddev.item():.2f}"),
            )

            obs, done, info = env.step(a_ego, e_lat_target)
            if info["collision"]:
                print(f"[vis] collision at t={env.t}")

    print("[vis] done. 창을 닫으면 종료됩니다.")
    import matplotlib.pyplot as plt
    plt.show()


# ============================================================
# 모드 2: 데이터 수집 — Inference 학습용
#   저장 항목
#     H       (N, M, 7)  : Representation 입력
#     y_next  (N, 4)     : 상대의 다음 관측 (recon target) → Inference.loss의 opp_next_obs_gt
#     label   (N,)       : 상대 성향 정수 라벨 (학습엔 안 씀. belief가 성향을 구분하는지 '평가'용)
#   ★ 라벨을 loss에 쓰지 않는 게 핵심. Inference는 unsupervised(VAE)로 성향을 잡아내야 하고,
#     label은 그게 실제로 됐는지 사후 검증(t-SNE / 분리도)에만 쓴다.
# ============================================================
def run_collect(n_episodes: int, seed: int, out_path: str):
    from config import PERSONALITIES
    types = list(PERSONALITIES.keys())
    type_to_idx = {t: i for i, t in enumerate(types)}

    sim_cfg = SimConfig(seed=seed)
    env = RacingEnv(sim_cfg=sim_cfg, track_cfg=TrackConfig())
    fw = FrameworkV0Partial()

    H_all, y_all, lab_all, ep_all = [], [], [], []

    with torch.no_grad():
        for ep in range(n_episodes):
            # 성향을 순환시켜 클래스 균형을 맞춘다
            opp_type = types[ep % len(types)]
            obs = env.reset(opp_type=opp_type, seed=seed + ep)
            fw.history = type(fw.history)(InfoConfig())   # 에피소드마다 히스토리 초기화

            done = False
            while not done:
                (_, _, _, _, _, a_ego, e_lat_target, H_t) = rollout_step(
                    fw, env, obs, sim_cfg.dt)

                obs, done, info = env.step(a_ego, e_lat_target)

                #* H_t(현재까지의 히스토리) → y(스텝 진행 후 상대 관측). 시점이 어긋나면 안 됨.
                H_all.append(H_t)
                y_all.append(env.opp_next_obs())
                lab_all.append(type_to_idx[opp_type])
                ep_all.append(ep)

            print(f"[collect] ep {ep:3d}  type={opp_type:12s}  steps={env.t:3d}  "
                  f"collision={info['collision']}")

    H = np.asarray(H_all, dtype=np.float32)
    y = np.asarray(y_all, dtype=np.float32)
    lab = np.asarray(lab_all, dtype=np.int64)
    epi = np.asarray(ep_all, dtype=np.int64)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, H=H, y=y, label=lab, episode=epi, types=np.array(types))
    print(f"\n[collect] saved {out}  H={H.shape}  y={y.shape}  "
          f"class counts={np.bincount(lab)}")


# ============================================================
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["vis", "collect"], default="vis")
    p.add_argument("--opp", default=None,
                   help="aggressive | conservative | blocker (생략 시 랜덤)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None, help="vis 모드 최대 스텝")
    p.add_argument("--episodes", type=int, default=30, help="collect 모드 에피소드 수")
    p.add_argument("--out", default="data/inference_dataset.npz")
    args = p.parse_args()

    if args.mode == "vis":
        run_vis(args.opp, args.seed, args.steps)
    else:
        run_collect(args.episodes, args.seed, args.out)
