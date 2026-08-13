"""
run_sim.py — [1]Information → [2]Representation → [4]Generation 만 돌리는 최소 스크립트

목적
  ego가 매 스텝 만들어내는 후보 궤적(candidates)이 제대로 나오는지 눈으로 확인한다.
  Inference / Prediction / Decision 은 일절 건드리지 않는다.

학습이 필요한가? — 아니다.
  · Information : 자료구조 (deque). 학습 요소 없음.
  · Generation  : 5차 다항식을 매 스텝 푸는 순수 수학. 파라미터가 없다.
  · Representation : 학습 대상이긴 하지만, ★ Generation이 h_t/z_O를 입력으로 쓰지 않는다.
                     따라서 랜덤 초기화 상태여도 궤적 결과는 완전히 동일하다.
                     여기서는 "shape이 맞게 흘러가는지"만 확인하는 용도로 넣어둔다.

실행
  python run_sim.py                          # 기본값으로 figs/generation.png 생성
  python run_sim.py --p 0.9,0.85 --steps 200
  python run_sim.py --snap 50                # 50번째 스텝을 스냅샷으로
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib
#matplotlib.use("Agg")          # 창을 띄우지 않고 파일로만 저장 (노트북/서버 공통)
import matplotlib.pyplot as plt

from config import SimConfig, TrackConfig, InfoConfig, RepConfig, GenConfig
from env import RacingEnv, personality_from_name
from information import HistoryBuffer
from representation import Representation
from generation import Generation


# ============================================================
# Decision 자리를 메우는 최소 휴리스틱
#   [6] Decision(MARL-PPO)이 들어오면 이 함수는 통째로 교체된다.
#   지금은 "중앙선에 가깝고 + 많이 전진하고 + 상대와 안 겹치는" 후보를 고른다.
# ============================================================
def pick_candidate(candidates, opp_state, dt):
    if not candidates:
        return None, None

    best, best_idx, best_cost = None, None, np.inf
    for i, tau in enumerate(candidates):
        T = len(tau)
        centerline_cost = float(np.mean(np.abs(tau[:, 1])))       # 중앙선 이탈량
        progress_cost = -float(tau[-1, 0] - tau[0, 0])            # 전진량 (클수록 좋으니 음수)

        # 상대가 등속으로 간다고 가정한 예측과의 최소거리
        opp_pred = np.stack([opp_state.s + opp_state.v * dt * np.arange(T),
                             np.full(T, opp_state.e_lat)], axis=1)
        d_min = float(np.min(np.linalg.norm(tau - opp_pred, axis=1)))
        collision_cost = 5.0 / max(d_min, 0.3)

        cost = 1.0 * centerline_cost + 0.5 * progress_cost + collision_cost
        if cost < best_cost:
            best, best_idx, best_cost = tau, i, cost
    return best, best_idx


# ============================================================
# 메인 루프
# ============================================================
def run(personality, seed, steps, snap_at, out_png):
    sim_cfg = SimConfig(seed=seed)
    env = RacingEnv(sim_cfg=sim_cfg, track_cfg=TrackConfig())

    history = HistoryBuffer(InfoConfig())     # [1]
    rep = Representation(RepConfig())         # [2]  (학습 안 함 — shape 확인용)
    rep.eval()
    gen = Generation(GenConfig())             # [4]

    obs = env.reset(opp_personality=personality, seed=seed)
    print(f"[run] opponent personality = {env.opp_personality} (~{env.opp_type})")
    print(f"[run] Representation은 랜덤 초기화 상태 — Generation 결과에 영향 없음")

    # 기록용
    log = dict(ncand=[], ego_s=[], ego_e=[], opp_s=[], opp_e=[],
               ego_v=[], opp_v=[], h_norm=[], z_norm=[])
    snap = None

    with torch.no_grad():
        for t in range(steps):
            ego, opp = obs["ego_state"], obs["opp_state"]

            # ---- [1] Information : 관측을 (10,7) 행렬로 누적
            history.push(ego, opp, obs["a_ego_prev"], obs["kappa"])
            H_t = torch.tensor(history.get_H(), dtype=torch.float32).unsqueeze(0)  # (1,10,7)

            # ---- [2] Representation : (1,10,7) -> h_t(1,32), z_O(1,16)
            #      ※ 아래 gen.generate()는 h_t/z_O를 쓰지 않는다. 흐름 확인용.
            h_t, z_O = rep(H_t)

            # ---- [4] Generation : 5x3 격자 -> 최대 15개 후보 (각 (18,2))
            candidates = gen.generate(ego, opp, env.track)

            # ---- [6] Decision 자리 (임시 휴리스틱)
            tau_sel, sel_idx = pick_candidate(candidates, opp, sim_cfg.dt)

            # ---- [7] Action 자리 : 선택 궤적의 첫 구간을 (a, e_lat_target) 명령으로
            if tau_sel is None:
                a_ego, e_lat_target = 0.0, ego.e_lat
            else:
                v_next = (tau_sel[1, 0] - tau_sel[0, 0]) / sim_cfg.dt
                a_ego = (v_next - ego.v) / sim_cfg.dt
                e_lat_target = float(tau_sel[-1, 1])

            # ---- 기록
            log["ncand"].append(len(candidates))
            log["ego_s"].append(ego.s); log["ego_e"].append(ego.e_lat)
            log["opp_s"].append(opp.s); log["opp_e"].append(opp.e_lat)
            log["ego_v"].append(ego.v); log["opp_v"].append(opp.v)
            log["h_norm"].append(float(h_t.norm())); log["z_norm"].append(float(z_O.norm()))

            if t == snap_at:
                snap = dict(t=t, cands=[c.copy() for c in candidates],
                            sel=None if tau_sel is None else tau_sel.copy(),
                            ego=ego, opp=opp)

            obs, done, info = env.step(a_ego, e_lat_target)
            if done:
                print(f"[run] episode ended at t={t}  collision={info['collision']}")
                break

    if snap is None:                       # snap_at이 에피소드보다 뒤였던 경우
        snap = dict(t=0, cands=[], sel=None,
                    ego=obs["ego_state"], opp=obs["opp_state"])

    draw(env, log, snap, out_png)
    #plt.show()


# ============================================================
# 그림 4장
# ============================================================
def draw(env, log, snap, out_png):
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    hw = env.track.half_width

    # (1) Generation 스냅샷 — 후보 부채꼴이 핵심
    A = ax[0, 0]
    A.axhline(0, color="k", ls="--", lw=.6)
    A.axhline(hw, color="k", lw=1.2); A.axhline(-hw, color="k", lw=1.2)
    for i, c in enumerate(snap["cands"]):
        A.plot(c[:, 0], c[:, 1], color="lightgray", lw=1.0,
               label="candidates" if i == 0 else None)
    if snap["sel"] is not None:
        A.plot(snap["sel"][:, 0], snap["sel"][:, 1], "g-", lw=2.5, label="selected")
    A.plot(snap["ego"].s, snap["ego"].e_lat, "bs", ms=10, label="ego")
    A.plot(snap["opp"].s, snap["opp"].e_lat, "rs", ms=10, label="opp")
    A.set_xlim(snap["ego"].s - 5, snap["ego"].s + 32)
    A.set_ylim(-hw - .4, hw + .4)
    A.set_title(f"[4] Generation @ t={snap['t']}   ({len(snap['cands'])}/15 feasible)")
    A.set_xlabel("s [m]"); A.set_ylabel("e_lat [m]")
    A.legend(fontsize=8); A.grid(alpha=.3)

    # (2) feasible 후보 수 — 필터가 실제로 작동하는지
    B = ax[0, 1]
    B.plot(log["ncand"], color="tab:purple", lw=1.5)
    B.axhline(15, color="gray", ls="--", lw=.8)
    B.set_ylim(-.5, 16)
    B.set_title("[4] feasible candidates / 15")
    B.set_xlabel("t"); B.grid(alpha=.3)

    # (3) 실제로 달린 경로 (Frenet 평면)
    C = ax[1, 0]
    C.axhline(hw, color="k", lw=1.2); C.axhline(-hw, color="k", lw=1.2)
    C.axhline(0, color="k", ls="--", lw=.6)
    C.plot(log["ego_s"], log["ego_e"], "b-", lw=1.8, label="ego path")
    C.plot(log["opp_s"], log["opp_e"], "r-", lw=1.8, label="opp path")
    C.set_ylim(-hw - .4, hw + .4)
    C.set_title("executed paths (Frenet)")
    C.set_xlabel("s [m]"); C.set_ylabel("e_lat [m]")
    C.legend(fontsize=8); C.grid(alpha=.3)

    # (4) [1]->[2] 흐름 확인 : 속도 + Representation 출력 norm
    D = ax[1, 1]
    D.plot(log["ego_v"], "b-", lw=1.5, label="ego v [m/s]")
    D.plot(log["opp_v"], "r-", lw=1.5, label="opp v [m/s]")
    D2 = D.twinx()
    D2.plot(log["h_norm"], color="gray", ls=":", lw=1, label="|h_t|")
    D2.plot(log["z_norm"], color="olive", ls=":", lw=1, label="|z_O|")
    D2.set_ylabel("Representation output norm")
    D.set_title(f"[1]->[2] signals   p_true={env.opp_personality.round(2)}")
    D.set_xlabel("t"); D.set_ylabel("v [m/s]")
    D.legend(fontsize=8, loc="upper left"); D2.legend(fontsize=8, loc="lower right")
    D.grid(alpha=.3)

    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=140)
    print(f"[run] saved {out_png}")


# ============================================================
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", dest="personality", default=None,
                    help="상대 성향 직접 지정: 예 --p 0.9,0.85 (생략 시 랜덤)")
    ap.add_argument("--opp", default=None,
                    help="preset: conservative | neutral | aggressive | blocker")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--snap", type=int, default=None, help="스냅샷을 뜰 스텝 (기본: 중간)")
    ap.add_argument("--out", default="figs/generation.png")
    args = ap.parse_args()

    pers = None
    if args.personality:
        a, b = args.personality.split(",")
        pers = np.array([float(a), float(b)], dtype=np.float32)
    elif args.opp:
        pers = personality_from_name(args.opp)

    run(pers, args.seed, args.steps,
        args.snap if args.snap is not None else args.steps // 2,
        args.out)