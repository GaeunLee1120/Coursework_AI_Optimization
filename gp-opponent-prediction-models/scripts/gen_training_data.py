#!/usr/bin/env python3
#! 학습용 주행 데이터 제작해서 SimData로 저장하는 파일 (데이터 생성 주행 과정)
#! mpcc로 ego, 상대를 시뮬레이션해서 상대, 선택한 후보를 pkl로 저장함
# 모델 학습, NLL 계산은 X xxxxx  mdn 예측도 안들어가고 그냥 mpcc로 시뮬레이션해서 선택한 후보를 저장하기만함
# 그래서 이거를 training.py로 representation+mdn 학습시켜서 checkpoint 저장시킴
# 그리고 실제로 mdn_run_sim.py에서 학습된 mdn으로 상대 미래 예측 -> mpcc 제어 -> 시뮬레이터로 한 단계 이동시킴

import copy
# 2026-12-07 coursework용 수정: 수집 결과 JSON 저장 및 Windows DLL 충돌을 피할 PyTorch import 순서 설정.
import json
import multiprocessing as mp
import torch  # Load PyTorch before CasADi on Windows to avoid a DLL initialization conflict.
from collections import deque
from pathlib import Path
import sys

# Allow direct execution from scripts/ without installing barcgp.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from barcgp.dynamics.models.model_types import DynamicBicycleConfig
from barcgp.common.pytypes import VehicleActuation, VehicleState, BodyLinearVelocity, ParametricPose
from barcgp.common.utils.file_utils import *
from barcgp.common.utils.scenario_utils import SimData, MDNSimData, ScenarioGenParams, ScenarioGenerator
from barcgp.controllers.MPCC_H2H_approx import MPCC_H2H_approx
from barcgp.simulation.dynamics_simulator import DynamicsSimulator
from barcgp.h2h_configs import *
from barcgp.common_control import run_pid_warmstart
from barcgp.mdn_config import GenConfig

# MDN 추가: source_codes는 GP 저장소와 같은 작업공간의 형제 폴더다.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from source_codes.generation import Generation

# Policy 선택: 시뮬레이터가 opponent 성향 지정
# Policy 종류: no_blocking, aggressive, only_left, only_right
# MPCC: 선택된 성향에 맞춰 opponent 제어
# Trajectory 생성: opponent의 실제 움직임 저장
# Policy label: 데이터 분류·평가용, MDN 입력 아님
# History: MDN이 실제로 관찰하는 데이터
# Representation: history에서 latent z_o 추론
# MDN: z_o + ego trajectory로 opponent 미래 예측
# Mode 3개: 가능한 opponent 미래 궤적 3개
# 같은 scenario 4회 실행: policy 차이만 비교하기 위함


# Rollout (초기 시나리오 125개 X 각 시나리오 정책 4개)
total_runs = 500
# 2026-12-07 coursework용 수정: 재현용 seed, 병렬 수집 수, 기존 데이터와 구분할 저장 경로 설정.
DATA_SEED = 0
NUM_WORKERS = 4
# Keep this acados pool apart from older GP/test pickles.
POOL_DIR = Path(train_dir) / "acados_pool_v1"

# 기존 GP 코드
# policy_name = 'aggressive_blocking'
# policy_dir = os.path.join(train_dir, policy_name)

#! 시뮬레이터의 Opponent MPCC가 이 중 하나로 움직이게 해서 서로 다른 행동 데이터를 만듦.
# MDN에 정책 이름을 입력하거나 4개 Class를 정답으로 학습시키는 구조는 아님.
OPPONENT_POLICIES = (
    ('no_blocking', None),
    ('aggressive_blocking', 'aggressive_blocking'),
    ('only_left', 'only_left'),
    ('only_right', 'only_right'),
)

# straight 추가 가능 (나중에...)
track_types = ['curve', 'chicane']

# 시뮬레이션 최대 시간 (초)
# 차가 트랙의 종료 조건에 먼저 도달하거나 MPCC가 실패하면 더 일찍 끝남.
T = 20


# 2026-12-07 coursework용 수정: 차량 크기를 반영해 충돌·트랙 이탈·비정상 상태 검사.
def check_rollout(ego_states, opponent_states, track):
    """Check finite states, vehicle footprints, track boundaries and collisions."""
    collisions = 0
    boundary_violations = 0
    finite = True
    min_distance = float("inf")
    for ego, opponent in zip(ego_states, opponent_states):
        boxes = []
        for state in (ego, opponent):
            values = [state.x.x, state.x.y, state.e.psi, state.p.s,
                      state.p.x_tran, state.v.v_long, state.v.v_tran]
            finite = finite and bool(np.isfinite(values).all())
            lateral_extent = 0.18 * abs(np.sin(state.p.e_psi)) + 0.10 * abs(np.cos(state.p.e_psi))
            if abs(state.p.x_tran) + lateral_extent > track.track_width / 2 + 0.01:
                boundary_violations += 1
            forward = np.array([np.cos(state.e.psi), np.sin(state.e.psi)])
            left = np.array([-forward[1], forward[0]])
            center = np.array([state.x.x, state.x.y])
            corners = [center + a * 0.18 * forward + b * 0.10 * left
                       for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
            boxes.append((np.array(corners), forward, left))
        distance = np.hypot(ego.x.x - opponent.x.x, ego.x.y - opponent.x.y)
        min_distance = min(min_distance, float(distance))
        overlap = True
        for axis in (boxes[0][1], boxes[0][2], boxes[1][1], boxes[1][2]):
            first = boxes[0][0] @ axis
            second = boxes[1][0] @ axis
            if first.max() < second.min() or second.max() < first.min():
                overlap = False
                break
        if overlap:
            collisions += 1
    return {"finite": finite, "collision_frames": collisions,
            "boundary_violation_frames": boundary_violations, "min_center_distance": min_distance}


'''
* Collect the actual data
'''
def main(args=None):
    # 2026-12-07 coursework용 수정: 기존 저장 성공 기록을 읽어 중복 수집을 건너뛰고 이어서 실행.
    global train_dir
    train_dir = str(POOL_DIR)
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    completed = {}
    if (POOL_DIR / "manifest.json").exists():
        previous = json.loads((POOL_DIR / "manifest.json").read_text(encoding="utf-8"))
        for row in previous["episodes"]:
            if row["saved"]:
                completed[(row["episode_id"], row["policy"])] = row
    np.random.seed(DATA_SEED)
    t = 0  # Initial time increment

    scen_params = ScenarioGenParams(types=track_types, egoMin=egoMin, egoMax=egoMax, tarMin=tarMin,
                                    tarMax=tarMax,
                                    width=width)
    scen_gen = ScenarioGenerator(scen_params)

    #! MDN을 위해 추가 수정됨: 전체 rollout을 opponent policy별로 균등 배분
    if total_runs % len(OPPONENT_POLICIES) != 0:
        raise ValueError('total_runs must be divisible by the number of opponent policies')

    scenarios_per_policy = total_runs // len(OPPONENT_POLICIES)
    params = []

    # 기존 GP 코드
    # for i in range(total_runs):
    #     params.append((dt, t, N, scen_gen.genScenario(), i))

    #! MDN을 위해 추가 수정됨: 동일한 scenario에서 각 opponent policy를 균등 실행
    for episode_id in range(scenarios_per_policy):
        # 2026-12-07 coursework용 수정: 곡선·시케인을 번갈아 생성하고 같은 시나리오를 네 정책에 공통 사용.
        scen_gen.types = [track_types[episode_id % len(track_types)]]
        scenario = scen_gen.genScenario()
        for policy_label, policy_arg in OPPONENT_POLICIES:
            params.append((dt, t, N, copy.deepcopy(scenario), episode_id, policy_label, policy_arg))

    # 2026-12-07 coursework용 수정: 두 솔버를 먼저 빌드해 여러 수집 프로세스의 중복 컴파일 방지.
    # Compile once before starting workers; they only load the built libraries.
    setup_scenario = params[0][3]
    ego_params = copy.deepcopy(mpcc_ego_params)
    ego_params.Q_xref = 50.0
    for config, controller_params, name in (
            (ego_dynamics_config, ego_params, "mpcc_h2h_ego"),
            (tar_dynamics_config, mpcc_tv_params, "mpcc_h2h_tv")):
        simulator = DynamicsSimulator(0, config, track=setup_scenario.track)
        controller = MPCC_H2H_approx(simulator.model, setup_scenario.track, controller_params, name=name)
        controller.initialize()
    # 2026-12-07 coursework용 수정: 미완료 작업을 병렬 실행하고 진행 상황·검사 결과를 manifest.json에 저장.
    results = []
    jobs = []
    for param in params:
        key = (param[4], param[5])
        if key in completed:
            results.append(completed[key])
        else:
            jobs.append(param)
    with mp.Pool(NUM_WORKERS) as workers:
        for result in workers.imap(run_job, jobs):
            results.append(result)
            with (POOL_DIR / "manifest.json").open("w", encoding="utf-8") as file:
                json.dump({"seed": DATA_SEED, "requested_runs": total_runs,
                           "completed_runs": len(results), "episodes": results}, file, indent=2)
            print("Progress", len(results), "/", total_runs,
                  "saved=", sum(row["saved"] for row in results), flush=True)


# 2026-12-07 coursework용 수정: 한 주행의 실행 실패를 기록하고 다른 주행의 수집은 계속 진행.
def run_job(param):
    global train_dir
    train_dir = str(POOL_DIR)
    try:
        return runSimulation(*param)
    except RuntimeError as error:
        return {"episode_id": param[4], "policy": param[5],
                "track": param[3].track_type, "saved": False, "error": str(error)}


# 기존 GP 코드
# def runSimulation(dt, t, N, scenario, id):
#     print('Sim', id)


#! 시뮬레이션 돌리는 함수 !!!
''' 
MDN 추가 : 기존 GP의 단일 policy_name 대신 policy_arg와 policy_label을 받는다.
policy_arg는 상대 MPCC의 행동을 정하고, policy_label은 저장 경로를 구분한다.
'''
def runSimulation(dt, t, N, scenario, episode_id, policy_label, policy_arg):

    #! <차량과 controller 설정>
    print('Sim', episode_id, policy_label)
    track_obj = scenario.track

    # ego, opponent dynamic simulator 만들기 (시작) 
    ego_dynamics_simulator = DynamicsSimulator(t, ego_dynamics_config, track=track_obj)
    tar_dynamics_simulator = DynamicsSimulator(t, tar_dynamics_config, track=track_obj)

    # Warmstart : pid로 몇 단계 먼저 주행시켜 mpcc의 초기 추정값을 준비
    tv_history, ego_history, _, ego_sim_state, tar_sim_state, egost_list, tarst_list = run_pid_warmstart(
        scenario, ego_dynamics_simulator, tar_dynamics_simulator, n_iter=n_iter, t=t)
    # 2026-12-07 coursework용 수정: PID 준비 주행에서 이미 충돌·이탈한 시나리오 제외.
    warmup_checks = check_rollout(egost_list, tarst_list, track_obj)
    if not warmup_checks["finite"] or warmup_checks["collision_frames"] or warmup_checks["boundary_violation_frames"]:
        raise RuntimeError("PID warm start has a collision, nonfinite state or track departure: " + str(warmup_checks))

    # MPCC Controller 생성
        # MDN 추가: xref 가중치만 별도 설정해 선택한 횡방향 후보를 ego MPCC가 추종한다.
        # 원래 GP 설정의 Q_xref=0은 외부 기준 궤적을 무시하므로 그대로 쓰면 안 된다.
    # Ego
    mdn_ego_params = copy.deepcopy(mpcc_ego_params)
    mdn_ego_params.Q_xref = 50.0
    mpcc_ego_controller = MPCC_H2H_approx(ego_dynamics_simulator.model, track_obj, mdn_ego_params, name="mpcc_h2h_ego")
    mpcc_ego_controller.initialize()
    mpcc_ego_controller.set_warm_start(*ego_history)

    # Opponent
    mpcc_tv_controller = MPCC_H2H_approx(tar_dynamics_simulator.model, track_obj, mpcc_tv_params, name="mpcc_h2h_tv")
    # Give the policy's lateral blocking target an actual cost weight.
    # 2026-12-07 coursework용 수정: 상대 정책이 정한 횡방향 차단 목표가 실제 비용에 반영되도록 가중치 설정.
    mpcc_tv_controller.Q_xref = 50.0
    mpcc_tv_controller.initialize()
    mpcc_tv_controller.set_warm_start(*tv_history)

    egopred_list = [None] * n_iter
    tarpred_list = [None] * n_iter

    # + MDN 추가: warmstart가 상태를 n_iter+1개 기록하므로 예측 목록도 같은 길이로 맞춘다.
    # 그래야 ego_states[i], tar_states[i], ego_preds[i], tar_preds[i]가 같은 시점 i를 가리킨다.
    # warmstart 하는 이유 : 최적해 자체가 아니라 솔버가 계산을 시작할 추정값 계산을 위해서 함. (현재 상태, constraint는 별도로 솔버에 전달됨)
    egopred_list.extend([None] * (len(egost_list) - len(egopred_list)))
    tarpred_list.extend([None] * (len(tarst_list) - len(tarpred_list)))

    # + MDN 추가: 후보는 선택한 시점에만 저장한다. 학습 샘플도 이 시점에서 시작한다.
    gen_cfg = GenConfig()
    if gen_cfg.dt != dt:
        raise ValueError("Generation dt must equal simulator dt")

    # Generation 객체를 만들어서 시뮬레이션 중에 Ego 후보 궤적을 생성
    generator = Generation(gen_cfg)
    rng = np.random.default_rng(episode_id)
    candidate_sets = [None] * len(egost_list)
    candidate_masks = [None] * len(egost_list)
    chosen_indices = [None] * len(egost_list)
    active_candidate = None
    plan_step = 0

    ego_prediction, tar_prediction = None, None
    done = False
    # 2026-12-07 coursework용 수정: 완전 수렴과 제약 만족 근사해의 사용 횟수, 최대 제약 잔차를 별도 집계.
    solver_counts = {"converged": 0, "feasible_iteration_limit": 0}
    max_constraint_residual = 0.0

    #! <현재 상태 t부터 t+dt까지 반복문>
    while ego_sim_state.t < T and not done:
        if tar_sim_state.p.s >= 1.9 * scenario.length or ego_sim_state.p.s >= 1.9 * scenario.length:
            break
        else:
            #* 1. EGO 유효 후보 하나를 랜덤 선택하고 H=12스텝 동안 유지한다.
            # 랜덤 선택하는 이유는 현재 RL이 없기 때문, Decision이 붙으면 이 선택만 교체하면 됨
            if active_candidate is None:
                generated = generator.generate_all(ego_sim_state, track=track_obj)
                available_indices = np.flatnonzero(generated["mask"])
                chosen_index = int(rng.choice(available_indices))
                active_candidate = generated["candidates"][chosen_index]
                plan_step = 0

            # update control inputs
            # 기존 GP 코드
            # info, b, exitflag = mpcc_tv_controller.step(tar_sim_state, tv_state=ego_sim_state, tv_pred=ego_prediction, policy=policy_name)

            #* 2. Policy_arg로 상대 MPCC의 네 행동 중 하나를 실행해 다양한 관측 궤적을 만든다.
            # 정책 이름은 MDN 입력이 아니며, 상대 행동은 기록된 상태 history에서 추론한다.
            #* <Target 입장>
            info, b, exitflag = mpcc_tv_controller.step(
                tar_sim_state,
                tv_state=ego_sim_state, # 상대 차량 입장에서는 ego가 target이므로 ego sim state를 전달
                tv_pred=ego_prediction, 
                policy=policy_arg,  # mpcc에 전달해서 실제 주행행동을 선택하는 값
            )
            # MPCC.step()은 (info, blocking, exitflag)를 반환한다.
            if not info["success"]:
                # 2026-12-07 coursework용 수정: 기존 라이선스 오류 처리 대신 acados 실패 시점·상태 코드 기록.
                print("Opponent acados MPCC failed:", episode_id, policy_label,
                      "t=", tar_sim_state.t, "status=", info["info"].acados_status)
                if not exitflag == 0:
                    # 기존 GP 코드
                    # print(f"{id} infeasible", exitflag)

                    #! MDN을 위해 추가 수정됨: policy label도 함께 출력
                    print(f"{episode_id} {policy_label} infeasible", exitflag)
                    done = True
                    break
            # MDN 추가: info.success가 거짓이면 출력을 학습 샘플로 쓰지 않는다.
            # 위 기존 분기는 exitflag가 0인 실패를 통과시키므로 여기서도 확인한다.
            if not info["success"]:
                done = True
                break


            #* <Ego 입장>
            solver_counts["converged" if info["info"].converged else "feasible_iteration_limit"] += 1
            max_constraint_residual = max(max_constraint_residual, max(info["info"].residuals[1:]))
            info, b, exitflag = mpcc_ego_controller.step(
                ego_sim_state, tv_state=tar_sim_state, tv_pred=tar_prediction,
                reference_trajectory=active_candidate, reference_step=plan_step,
            )
            # ego MPCC 역시 (info, blocking, exitflag)를 반환한다.
            if not info["success"]:
                # 2026-12-07 coursework용 수정: 실패한 제어 입력은 시뮬레이터에 적용하기 전에 중단.
                print("Ego acados MPCC failed:", episode_id, policy_label,
                      "t=", ego_sim_state.t, "status=", info["info"].acados_status)
                # print(f"{id} infeasible")
                # return
                # MDN 추가: ego 계획이 실패하면 후보 입력으로 사용할 수 없어 이 rollout을 끝낸다.
                done = True
                break

            # "Plan_step"은 선택한 ego 후보를 몇 번째 시점까지 실행 했는지 세는 번호 
            # 후보를 처음부터 검사       
            solver_counts["converged" if info["info"].converged else "feasible_iteration_limit"] += 1
            max_constraint_residual = max(max_constraint_residual, max(info["info"].residuals[1:]))
            # 2026-12-07 coursework용 수정: 비상 감속 후보는 일반 후보 조건부 학습 샘플에서 제외.
            if plan_step == 0 and not generated["emergency"]:
                candidate_sets[-1] = generated["candidates"]
                candidate_masks[-1] = generated["mask"]
                chosen_indices[-1] = chosen_index



            # ➊. 상대 MPCC의 계획을 tar_prediction에 저장하고 xy_cov=0.001을 붙입니다. 
            # ➋. 다음 주행 반복에서 ego MPCC가 이를 tv_pred=tar_prediction으로 받습니다. 
            # ➌. 충돌 회피 제약이 활성화된 시점에는 sqrt(0.001)을 여유 거리에 반영합니다.
            
            #* <Target 입장>
            # Step forward
            tar_prediction = mpcc_tv_controller.get_prediction().copy() 
            # 이번 mpcc가 만든 궤적을 현재 시점의 기록으로 고정하기 위해서 copy해둠
            # 나중 반복에서 controller prediction이 갱신되어도, 저장된 기록이 함께 바뀌지 않도록 copy()로 별도 객체를 만든다.
            tar_prediction.t = tar_sim_state.t
            tar_prediction.xy_cov = np.repeat(np.diag([0.001, 0.001])[np.newaxis, :, :], 11, axis=0)
                # 2x2 공분산 행렬을 시점별로 담는 필드, 현재는 0.001로 고정. 나중에 MDN이 예측한 상대 궤적의 불확실성을 담을 수 있다.
                # mdn이 예측한 상대 궤적의 불확실성이 곧, ego MPCC가 충돌 회피 제약을 얼마나 여유있게 적용할지 결정하는 값이 된다.

            # 1. 현재 tar_states[i]에서 계산한 계획을 tar_preds[i]에 기록한다. (MDN 추가)
            # tar_preds는 MPCC의 예측이며, 실제 상대 미래 정답은 이후 tar_states에서 얻는다.
            tarpred_list[-1] = tar_prediction
            tar_dynamics_simulator.step(tar_sim_state)
            track_obj.update_curvature(tar_sim_state)

            #* <Ego 입장>
            # Step forward
            ego_prediction = mpcc_ego_controller.get_prediction().copy()
            ego_prediction.t = ego_sim_state.t
            ego_prediction.xy_cov = np.repeat(np.diag([0.001, 0.001])[np.newaxis, :, :], 11, axis=0)

            # 2. 현재 ego_states[i]에서 계산한 계획을 ego_preds[i]에 기록한다. (MDN 추가)
            # 시점 i의 ego 후보를 시점 i+1 이후 실제 상대 궤적과 짝지을 수 있게 한다.
            egopred_list[-1] = ego_prediction
            ego_dynamics_simulator.step(ego_sim_state)

            # log states
            # state는 정답(실제 궤적), prediction은 mpcc가 계산한 계획, candidate는 ego 후보 궤적
            egost_list.append(ego_sim_state.copy())
            tarst_list.append(tar_sim_state.copy())
            egopred_list.append(ego_prediction)
            tarpred_list.append(tar_prediction)

            # MDN 추가: 위 기존 append는 유지한다. 
            # 방금 추가한 새 상태에는 아직 계획이 계산되지 않았으므로 None으로 비우고, 다음 반복에서 같은 index를 채운다.
            egopred_list[-1] = None
            tarpred_list[-1] = None
            candidate_sets.append(None)
            candidate_masks.append(None)
            chosen_indices.append(None)

            # plan_step은 새 후보를 고를 때 0으로 시작해서, 매 주행 반복마다 1씩 증가함 (일종의 flag)
            plan_step += 1
            if plan_step == gen_cfg.horizon:
                active_candidate = None
            # print('Current time', ego_sim_state.t)

    # 후보를 기록한 시점이 하나라도 있는지 검사 (MDN 추가)
    # 학습 데이터셋은 후보가 기록된 시점만 골라서 과거 상태 + ego 후보 -> 이후 실제 상대 궤적이라는 샘플을 만듦
    # 그래서 후보가 하나도 없는 rollout은 저장해봐야 mdn을 위한 학습 샘플에 쓸 시점이 없음
    if not any(candidates is not None for candidates in candidate_sets):
        raise RuntimeError(
            f"Episode {episode_id} ({policy_label}) has no successful MPCC plan; "
            "cannot save an MDN training rollout"
        )

    # 시뮬레이션이 끝나면 SimData 객체를 만들어서 저장한다. (MDN 추가)
    scenario_sim_data = MDNSimData(
        scenario, len(egost_list), egost_list, tarst_list, egopred_list, tarpred_list,
        candidate_sets, candidate_masks, chosen_indices,
    )

    # 2026-12-07 coursework용 수정: 실패 이전 정상 실행 구간 중 정답 12스텝이 모두 있는 후보 기록만 보존.
    # 2026-12-07 coursework용 수정: 충돌·이탈·비정상 상태가 있는 주행은 저장하지 않고 사유 기록.
    # Record failed trials too, but keep them out of the training pool.
    # A solver failure has not been applied to the simulator. Keep only
    # complete, successfully executed horizons before that failure.
    complete_plans = 0
    for i, candidate in enumerate(candidate_sets):
        if candidate is None:
            continue
        if i + gen_cfg.horizon < len(egost_list):
            complete_plans += 1
        else:
            candidate_sets[i] = None
            candidate_masks[i] = None
            chosen_indices[i] = None
    summary = {"episode_id": episode_id, "policy": policy_label,
               "track": scenario.track_type, "duration": float(ego_sim_state.t),
               "states": len(egost_list), "complete_plans": complete_plans,
               "solver_counts": solver_counts,
               "max_constraint_residual": max_constraint_residual,
               "terminated_by_solver": done,
               "saved": complete_plans > 0}
    summary["checks"] = check_rollout(egost_list, tarst_list, track_obj)
    checks = summary["checks"]
    summary["saved"] = summary["saved"] and checks["finite"] and checks["collision_frames"] == 0 and checks["boundary_violation_frames"] == 0
    if not summary["saved"]:
        summary["error"] = "MPCC failure, incomplete horizon, collision, nonfinite state or track departure; see checks"
        return summary

    # 기존 GP 코드
    # root_dir = os.path.join(policy_dir, scenario.track_type)
    # create_dir(path=root_dir)
    # pickle_write(scenario_sim_data, os.path.join(root_dir, str(id) + '.pkl'))

    # SimData 형식은 유지하고 policy_label/track_type별 폴더에 저장한다. (MDN 추가)
    # 같은 episode_id를 4개의 정책에서 재사용해도 경로가 달라 덮어쓰지 않는다.
    root_dir = os.path.join(train_dir, policy_label, scenario.track_type)
    create_dir(path=root_dir)
    pickle_write(scenario_sim_data, os.path.join(root_dir, str(episode_id) + '.pkl'))
    return summary


if __name__ == '__main__':
    main()
