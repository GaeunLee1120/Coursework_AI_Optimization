"""
E6. 데이터 수집 -- predictor 학습 데이터 생성

한 에피소드 = 트랙 1개 + theta 1개 + ego 모드 1개 (모두 에피소드 내 불변)

핵심 설계 두 가지
-----------------
1) full commit  (replan_interval == GenConfig.horizon == T)
   ego는 고른 후보 궤적 tau_a를 T스텝 "끝까지" 실행한다.
   이렇게 하면 계획 위치 == 실제 위치가 되어 target의 기준 좌표계 모호성이
   사라진다. interval < T 로 하면 t>interval 구간에서 ego가 계획을 이탈해
   "무엇에 대한 상대 위치인가"가 애매해지고 라벨 노이즈가 생긴다.
   부수 효과: 인접 샘플의 target 중복이 0 -> 실효 표본 수가 그대로 유지된다.

2) ego 모드는 에피소드 단위 고정
   decision point마다 바꾸면 ego가 일관성 없이 움직여 H_t(특히 a_ego_prev)가
   비현실적이 되고, 배치 시에는 학습된 RL 정책이 일관되게 운전하므로
   train/test 불일치가 생긴다.

한 샘플의 내용
--------------
  H_t     (M, 9)   과거 M스텝 상호작용        -> E2 encoder 입력
  tau_a   (T, 2)   ego가 실행한 후보 [s, e_lat] -> E5 조건부 입력
  target  (T, 2)   상대의 실제 관측 궤적       -> E5 NLL의 정답
                     target[t,0] = s_opp(t) - tau_a.s(t)   (종방향 간격)
                     target[t,1] = e_lat_opp(t)
  cand_mask (5,)   feasibility 마스크. E8의 action masking에 필요
  cand_idx         실행한 후보의 인덱스

!! target의 Δs를 tau_a 기준으로 재는 이유
   Decision은 추론 시점에 '실제 미래 ego 위치'를 모르고 tau_a만 안다.
   따라서 학습 때도 tau_a를 기준으로 재야 추론 시 계산이 정확히 일치한다.
   (추종기의 tracking error는 라벨에 흡수된다 -- 배치 때도 같은 오차가 생긴다)

!! 에피소드 단위로 저장하는 이유
   train/val 분할이 반드시 에피소드 단위여야 한다. 스텝 단위로 자르면 같은
   theta가 양쪽에 나타나 encoder가 일반화 대신 그 theta를 암기한다 (정보 누수).
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from typing import Optional

import numpy as np

from source_codes.config import (
    InfoConfig, GenConfig, OppConfig, TrackConfig, VehicleConfig,
    InitConfig, CollectConfig, SimConfig,
)
from source_codes.common.file_utils import create_dir, pickle_write
from source_codes.env import (
    RacingEnv, sample_theta, normalize_theta, coarse_label, sample_track,
    sample_ego_mode, select_candidate, follow_reference, delta_s,
)
from source_codes.E1_information import HistoryBuffer
from source_codes.E4_generation import Generation


DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


# ============================================================
def run_episode(ep_id: int, seed: int) -> Optional[dict]:
    """
    한 에피소드를 굴려 샘플들을 모아 반환한다. 워커 프로세스에서 실행된다.

    [gp-repo 출처] scripts/gen_training_data.py 의 runSimulation(dt,t,N,scenario,id)
      가져온 것 : 에피소드 단위 함수로 만들어 워커에 뿌리는 구조,
                  scenario(트랙+초기조건) 생성 -> 시뮬레이터 2개 -> while 루프
                  -> 상태 로깅 -> pickle 저장 흐름.
      바꾼 것   : (1) 상대 컨트롤러를 MPCC -> OpponentPolicy(연속 theta)
                  (2) policy_name(discrete 라벨) -> theta(연속 4차원) 샘플링
                  (3) "샘플" 개념 추가 -- 원본은 전체 궤적을 통째로 저장하고
                      나중에 SampleGenerator가 3스텝마다 잘랐다. 우리는
                      decision point마다 (H_t, tau_a, target)을 바로 만든다.
                  (4) s >= 1.9*track_length 종료 조건 제거 (랩 wrap 허용)

    returns: 에피소드 레코드 dict (샘플이 0개면 None)
    """
    rng = np.random.default_rng(seed)
    info_c, gen_c, opp_c = InfoConfig(), GenConfig(), OppConfig()
    trk_c, veh_c, ini_c = TrackConfig(), VehicleConfig(), InitConfig()
    col_c, sim_c = CollectConfig(), SimConfig()

    T = gen_c.horizon
    assert col_c.replan_interval == T, "full commit 전제: replan_interval == horizon"

    # --- 에피소드 고정 요소 ---
    theta = sample_theta(opp_c, rng)               # 상대 성향 (에피소드 내 불변)
    track_type, track = sample_track(trk_c, rng)   # 트랙 종류 랜덤
    ego_mode = sample_ego_mode(col_c, rng)         # ego 후보 선택 모드 랜덤

    env = RacingEnv(track, theta, opp_c, veh_c, sim_c, rng)
    obs = env.reset(ini_c)
    buf = HistoryBuffer(info_c, track)
    gen = Generation(gen_c)
    half_w = track.track_width / 2.0

    samples = []
    terminated = None
    step = 0

    while step < col_c.episode_steps:
        # ---- 버퍼가 찰 때까지는 제자리 추종만 (샘플 안 뜸) ----
        if not buf.is_ready():
            buf.push(**obs)
            u = follow_reference(env.ego,
                                 np.array([[env.ego.p.s + env.ego.v.v_long * gen_c.dt * i,
                                            env.ego.p.x_tran] for i in range(2)]),
                                 0, veh_c, half_w, gen_c.dt)
            obs, done, info = env.step(u)
            step += 1
            if done:
                terminated = "collision" if info["collision"] else "off_track"
                break
            continue

        # ---- decision point: 후보 생성 -> 하나 선택 -> T스텝 full commit ----
        H_t = buf.get().copy()                               # (M, 9)
        cands_all = gen.generate_all(env.ego, env.opp, track)  # 고정 길이 5개 + mask
        cands, mask = cands_all["candidates"], cands_all["mask"]
        feasible = [c for c, m in zip(cands, mask) if m]
        if len(feasible) == 0:
            break                                            # 갈 곳이 없으면 종료

        k_local = select_candidate(feasible, ego_mode, env.ego, env.opp, track, rng)
        tau_a = feasible[k_local]                             # (T, 2) = [s, e_lat]
        cand_idx = int(np.where(mask)[0][k_local])            # 고정 5개 기준 인덱스

        # T스텝 실행하며 상대 궤적을 기록
        traj = np.zeros((T, 2), dtype=float)
        ok = True
        for t in range(T):
            u = follow_reference(env.ego, tau_a, t, veh_c, half_w, gen_c.dt)
            obs, done, info = env.step(u)
            buf.push(**obs)
            step += 1
            # target: 상대 위치를 "계획된 ego 위치" 기준으로
            traj[t, 0] = delta_s(track, tau_a[t, 0], env.opp.p.s)   # 종방향 간격
            traj[t, 1] = env.opp.p.x_tran                           # 상대 횡위치
            if done:
                terminated = "collision" if info["collision"] else "off_track"
                ok = False
                break

        if ok:
            samples.append(dict(H_t=H_t.astype(np.float32),
                                tau_a=tau_a.astype(np.float32),
                                target=traj.astype(np.float32),
                                cand_idx=cand_idx,
                                cand_mask=np.asarray(mask, dtype=bool)))
        else:
            break

    if len(samples) == 0:
        return None

    return dict(
        ep_id=ep_id,
        theta_raw=theta.astype(np.float32),                      # 원값 (해석/시각화)
        theta_norm=normalize_theta(theta, opp_c).astype(np.float32),  # 학습 타깃
        coarse=coarse_label(theta, opp_c),                       # 시각화 전용
        track_type=track_type,
        ego_mode=ego_mode,
        terminated=terminated,
        n_steps=step,
        samples=samples,
    )


# ============================================================
def main():
    """
    [gp-repo 출처] scripts/gen_training_data.py 의 main()
      mp.Pool(processes=N).starmap(runSimulation, params) 병렬 수집 패턴을
      그대로 따르고, 수집 통계 출력을 추가했다 (상호작용이 실제로 일어났는지
      확인하는 진단 -- 이 출력이 실제로 속도 불일치 문제를 잡아냈다).
    """
    col_c = CollectConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_episodes", type=int, default=col_c.n_episodes)
    ap.add_argument("--n_workers", type=int, default=col_c.n_workers)
    ap.add_argument("--seed", type=int, default=col_c.seed)
    ap.add_argument("--out", type=str, default=DATA_DIR)
    args = ap.parse_args()

    create_dir(args.out)
    print(f"[E6] {args.n_episodes} 에피소드, {args.n_workers} workers -> {args.out}")
    print(f"     예상: 에피소드당 ~{col_c.samples_per_episode} 샘플 "
          f"(= (episode_steps {col_c.episode_steps} - T 18 - M 10) / replan {col_c.replan_interval})")

    jobs = [(i, args.seed + i) for i in range(args.n_episodes)]
    with mp.Pool(processes=args.n_workers) as pool:
        records = pool.starmap(run_episode, jobs)

    records = [r for r in records if r is not None]
    n_samples = sum(len(r["samples"]) for r in records)
    n_theta = len(records)

    pickle_write(records, os.path.join(args.out, "episodes.pkl"))

    # 수집 통계 -- 상호작용이 실제로 일어났는지 확인하는 용도
    print(f"[E6] 에피소드 {n_theta} / 샘플 {n_samples:,} (서로 다른 theta {n_theta}점)")
    term = {}
    for r in records:
        term[r["terminated"]] = term.get(r["terminated"], 0) + 1
    print(f"     종료 사유: {term}")
    for key in ("track_type", "ego_mode"):
        d = {}
        for r in records:
            d[r[key]] = d.get(r[key], 0) + 1
        print(f"     {key}: {d}")
    if n_samples:
        gaps = np.concatenate([[abs(s["target"][:, 0]).min() for s in r["samples"]]
                               for r in records if r["samples"]])
        print(f"     최근접 종방향 간격 |Δs|min: 중앙값 {np.median(gaps):.3f} m, "
              f"10퍼센타일 {np.percentile(gaps, 10):.3f} m")
        print(f"     (이 값이 크면 상호작용이 약해 z_O가 배울 신호가 부족하다는 뜻)")


if __name__ == "__main__":
    main()
