#!/usr/bin/env python3
#! 주행 중 predictor 호출하는 파일
import copy
import os
import pickle
import gc
from random import seed
import torch, gpytorch
import numpy as np
from collections import deque
from pathlib import Path
from types import SimpleNamespace
import sys

# Allow direct execution from scripts/ without installing barcgp.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from barcgp.common.utils.file_utils import *
from barcgp.common.pytypes import VehicleActuation, VehicleState, BodyLinearVelocity, ParametricPose, VehiclePrediction
from barcgp.dynamics.models.model_types import DynamicBicycleConfig
from barcgp.common.utils.scenario_utils import SimData, smoothPlotResults, ScenarioGenParams, ScenarioGenerator, EvalData, post_gp
from barcgp.controllers.MPCC_H2H_approx import MPCC_H2H_approx
from barcgp.simulation.dynamics_simulator import DynamicsSimulator
from barcgp.h2h_configs import *

from barcgp.common_control import run_pid_warmstart

# MDN 추가: 학습 때와 같은 후보 길이와 history 길이를 사용한다.
from barcgp.mdn_config import GenConfig, MDN_HISTORY
from barcgp.prediction.trajectory_predictor import MDNPredictor

# MDN 추가: Generation/HistoryBuffer는 GP 저장소의 형제 폴더에 있다.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from source_codes.generation import Generation
from source_codes.information import HistoryBuffer


# MDN 실행 설정: 이 값들만 바꾸고 python scripts/mdn_run_sim.py로 실행한다.

# 학습 파일 training.py에서 저장한 체크포인트와 같은 경로를 지정해야 한다.
CHECKPOINT_PATH = Path(gp_dir) / "mdn_checkpoint.pt"
OUTPUT_PATH = Path(gp_dir) / "mdn_run_sim.pkl"

# 같은 SEED는 초기 시나리오와 후보 선택을 재현해 비교 실험에 쓴다.
# seed는 무작위 선택을 재현하기 위한 숫자 설정임.
SEED = 0

# 학습 데이터 생성 때 사용한 상대 정책 중 하나를 고른다.
POLICY = "aggressive_blocking"  # no_blocking / aggressive_blocking / only_left / only_right

# 평가는 저장만 하고 끝내는 것이 편리하므로, 화면 재생을 원할 때만 True로 바꾼다.
PLOT = False


def main():
    if POLICY not in ("no_blocking", "aggressive_blocking", "only_left", "only_right"):
        raise ValueError(f"Unknown opponent policy: {POLICY}")

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"학습된 MDN 체크포인트가 없습니다: {CHECKPOINT_PATH}")

    # MDN 추가: 같은 seed면 시나리오 생성과 후보 선택이 반복 실행에서 재현된다.
    # 첫 실행:  seed=0 → 시나리오 A 선택 → 후보 선택 순서 A
    # 다시 실행: seed=0 → 시나리오 A 선택 → 후보 선택 순서 A
    # 다시 실행: seed=1 → 다른 시나리오·선택 순서가 나올 수 있음
    np.random.seed(SEED)
    
    # MDN 추가: 사용 가능한 장치에 맞춰 저장된 모델을 불러온다.
    use_GPU = torch.cuda.is_available()
    gen_scenario = True  # Controls whether to generate new scenario or use saved pkl

    #! Predictor MDN으로 변경
    predictor_class = MDNPredictor  # Either None or one of trajectory_predictor classes
    use_predictions_from_module = True  # Set to true to use predictions generated from `predictor_class`, otherwise use true predictions from MPCC

    # 기존 GP 코드 (보존): policy_name = "aggressive_blocking"
    # MDN 추가: 학습에 사용한 네 상대 정책을 각각 시험할 수 있다.
    policy_name = None if POLICY == "no_blocking" else POLICY
    M = MDN_HISTORY  # MDN 추가: 학습과 같은 Representation history 길이
    T = 20  # Max number of seconds to run experiment
    t = 0  # Initial time increment 
    
    if gen_scenario:
        # MDN 추가: 학습 데이터와 같은 curve/chicane 트랙을 써서 트랙 차이가
        # 예측 성능에 끼치는 영향을 처음 비교에서는 줄인다.
        scen_params = ScenarioGenParams(types=['curve', 'chicane'], egoMin=egoMin, egoMax=egoMax, tarMin=tarMin, tarMax=tarMax, width=width)
        scen_gen = ScenarioGenerator(scen_params)
        scenario = scen_gen.genScenario()
    else:
        scenario_sim_data = pickle_read(os.path.join(gp_dir, 'testcurve.pkl'))
        scenario = scenario_sim_data.scenario_def

    track_name = scenario.track_type
    track_obj = scenario.track

    ego_dynamics_simulator = DynamicsSimulator(t, ego_dynamics_config, track=track_obj)
    tar_dynamics_simulator = DynamicsSimulator(t, tar_dynamics_config, track=track_obj)

    tv_history, ego_history, vehiclestate_history, ego_sim_state, tar_sim_state, egost_list, tarst_list = \
        run_pid_warmstart(scenario, ego_dynamics_simulator, tar_dynamics_simulator, n_iter=n_iter, t=t)

    #! TODO : MPCC 후보 추종 가중치 수정해야됨
    # MDN 추가: 학습 데이터 생성 때와 같은 MPCC 후보 추종 가중치를 쓴다.
    # 원래 MPCC의 Q_xref=0이면 선택한 후보의 횡방향 기준이 제어에 반영되지 않는다.
    #* Controller 생성
    mdn_ego_params = copy.deepcopy(mpcc_ego_params)
    mdn_ego_params.Q_xref = 50.0
    mpcc_ego_controller = MPCC_H2H_approx(ego_dynamics_simulator.model, track_obj, mdn_ego_params, name="mpcc_h2h_ego", track_name=track_name)
    mpcc_ego_controller.initialize()
    mpcc_ego_controller.set_warm_start(*ego_history)

    mpcc_tv_params.vectorize_constraints()
    mpcc_tv_controller = MPCC_H2H_approx(tar_dynamics_simulator.model, track_obj, mpcc_tv_params, name="mpcc_h2h_tv", track_name=track_name)
    mpcc_tv_controller.initialize()
    mpcc_tv_controller.set_warm_start(*tv_history)

    # MDN 추가: 학습된 Representation+MDN을 함께 로드한다. 입력 history와 생성 후보의 길이가 학습 때와 같아야 예측 시점이 맞는다.
    predictor = MDNPredictor(
        N=N, track=track_obj, checkpoint_path=str(CHECKPOINT_PATH),
        device="cuda" if use_GPU else "cpu",
    )
    gen_cfg = GenConfig()
    if gen_cfg.dt != dt or gen_cfg.horizon != predictor.horizon:
        raise ValueError("Generation dt/horizon must match simulator and MDN checkpoint")
    generator = Generation(gen_cfg)
    rng = np.random.default_rng(SEED)

    # MDN 추가: warmstart 상태까지 history에 넣는다. 마지막 행이 현재 상태다.
    # Representation은 최근 M개 상태가 필요하므로 첫 예측 전에 버퍼를 채운다.
    history = HistoryBuffer(SimpleNamespace(M=M, z_dim=predictor.mdn.representation.z_dim), track_obj)
    for ego, opponent in zip(egost_list, tarst_list):
        # 저장된 상태의 u_a는 그 상태에 도달할 때 적용한 제어다.
        history.push(ego, opponent, ego.u.u_a, opponent.lookahead.curvature)
    if not history.is_ready():
        raise ValueError("Warmstart did not provide enough interaction history")

    # 기존 GP 코드 (보존): 예측 목록을 warmstart 반복 수로 초기화했다.
    # gp_tarpred_list = [None] * n_iter
    # egopred_list = [None] * n_iter
    # tarpred_list = [None] * n_iter
    
    # MDN 추가: 상태와 예측이 같은 index를 가리키도록 실제 상태 목록 길이에 맞춘다.
    # 평가 때 시점 i의 예측을 시점 i+1 이후 실제 상대 궤적과 비교하기 위해서다.
    mdn_tarpred_list = [None] * len(egost_list)
    egopred_list = [None] * len(egost_list)
    tarpred_list = [None] * len(tarst_list)

    #* 후보, 유효 mask, 실제 선택 index와 모든 상대 mode를 계획 시작 시점에 저장
    # 정답 미래 궤적은 선택되어 실행된 후보에 대해서만 관측할 수 있다.
    candidate_sets = [None] * len(egost_list)   # ego가 선택할 수 있었던 후보 전체
    candidate_masks = [None] * len(egost_list)  # 그 중 generator가 유효하다고 판단한 후보
    chosen_indices = [None] * len(egost_list)   # 실제로 선택해 ego MPCC에 전달한 후보의 인덱스
    conditioned_predictions = [None] * len(egost_list)  # 각 후보에 대해 MDN이 예측한 상대 미래의 여러 mode와 확률

    ego_prediction, tar_prediction = None, None #  ego MPCC가 계산한 ego의 미래 주행 계획 / 상대 차량 MPCC가 계산한 상대의 미래 주행 계획
    active_candidate, active_prediction = None, None    # 이번에 선택해 실행 중인 EGO 후보 궤적 / 그 후보를 조건으로 mdn이 예측한 상대 미래 중 최고 확률 mode
    plan_step = 0   # 선택한 후보를 지금 몇 번째 시점까지 실행 중인지 나타내는 번호 (horizon 길이의 후보를 H=12스텝 동안 유지하며, 그 이후 새 후보를 선택한다.)


    #! 실제 시뮬레이션 반복 루프
    while ego_sim_state.t < T:
        if tar_sim_state.p.s >= 1.9 * scenario.length or ego_sim_state.p.s >= 1.9 * scenario.length:
            break
        else:
            # 기존 GP 코드 (보존): MPCC 계획 하나를 predictor에 바로 전달했다.
            # if predictor:
            #     ego_pred = mpcc_ego_controller.get_prediction()
            #     if ego_pred.s is not None:
            #         tv_pred = predictor.get_prediction(ego_sim_state, tar_sim_state, ego_pred)
            #         gp_tarpred_list.append(tv_pred.copy())
            #     else:
            #         gp_tarpred_list.append(None)

            # MDN 추가: 후보 5개를 만들고 유효한 것들 중 하나를 랜덤 선택한다.
                # Decision 모듈이 아직 없으므로 학습 데이터 생성과 같은 선택 방식을 쓴다.
                # 매 스텝 후보를 바꾸면 기록한 계획과 실제 ego 움직임이 어긋나므로 선택한 후보를 H=12스텝 동안 유지한다.
            new_plan = active_candidate is None

            # MDN 추가: 후보를 새로 만들 때만 predictor에 전달한다. 선택한 후보를 유지하는 동안에는 predictor가 같은 후보를 조건으로 예측하도록 한다.
            if new_plan:
                generated = generator.generate_all(ego_sim_state, track=track_obj)
                chosen_index = int(rng.choice(np.flatnonzero(generated["mask"])))
                conditioned = predictor.get_candidate_predictions(
                    ego_sim_state, tar_sim_state, generated["candidates"], history.get(),
                )
                active_candidate = generated["candidates"][chosen_index]

                # 모든 mode는 평가용으로 저장한다. 현재 MPCC 입력은 단일 예측형식이므로 선택 후보의 가장 확률 높은 mode 하나를 제어에 쓴다.
                active_prediction = max(
                    conditioned[chosen_index].opponent_modes,
                    key=lambda mode: mode.probability,
                ).prediction
                plan_step = 0   # 다른 새로운 후보의 첫 step부터 시작한다는 뜻

            # 예측의 시작 시각을 유지한다. MPCC가 지난 스텝 수만큼 배열을 밀어, 읽어 계획 t+1과 상대 예측 t+1이 같은 시점을 가리키게 한다.
            # 시각 t0: ego 후보 12개 점 선택 → MDN이 상대 미래 12개 점 예측
            # 시각 t1: 차량 상태는 갱신됨 → MDN은 다시 호출하지 않음
            # MPCC는 예전 예측에서 t1 이후 부분을 꺼내 새로 계산
            tv_pred = active_prediction

            # Target agent one step prediction
            info, b, exitflag = mpcc_tv_controller.step(tar_sim_state, tv_state=ego_sim_state, tv_pred=ego_prediction, policy=policy_name)
            if not info["success"]:
                print(f"TV infeasible - Exitflag: {exitflag}")
                break

            # Ego agent one step prediction
            # 기존 GP 코드 (보존): 외부 기준 후보 없이 ego MPCC를 실행했다.
            # info, b, exitflag = mpcc_ego_controller.step(
            #     ego_sim_state, tv_state=tar_sim_state,
            #     tv_pred=tv_pred if use_predictions_from_module else tar_prediction)
            info, b, exitflag = mpcc_ego_controller.step(
                ego_sim_state, tv_state=tar_sim_state,
                tv_pred=tv_pred if use_predictions_from_module else tar_prediction,
                reference_trajectory=active_candidate, reference_step=plan_step,
            )
            if not info["success"]:
                print(f"EGO infeasible - Exitflag: {exitflag}")
                break

            # mdn prediction 저장: 시점 i의 예측을 시점 i+1 이후 실제 상대 궤적과 비교하기 위해서다.
            mdn_tarpred_list[-1] = tv_pred.copy()
            if new_plan:
                candidate_sets[-1] = generated["candidates"]
                candidate_masks[-1] = generated["mask"]
                chosen_indices[-1] = chosen_index
                conditioned_predictions[-1] = conditioned

            #* step forward
            tar_prediction = mpcc_tv_controller.get_prediction().copy()
            tar_prediction.t = tar_sim_state.t
            tarpred_list[-1] = tar_prediction
            tar_dynamics_simulator.step(tar_sim_state)
            track_obj.update_curvature(tar_sim_state)

            ego_prediction = mpcc_ego_controller.get_prediction().copy()
            ego_prediction.t = ego_sim_state.t
            egopred_list[-1] = ego_prediction
            ego_dynamics_simulator.step(ego_sim_state)

            #* log states
            egost_list.append(ego_sim_state.copy())
            tarst_list.append(tar_sim_state.copy())
            # 기존 GP 코드 (보존): 새 상태 index에도 직전 계획을 그대로 append했다.
            # egopred_list.append(ego_prediction)
            # tarpred_list.append(tar_prediction)
            
            # MDN 추가 : 새 상태의 계획은 다음 반복에서 계산하므로 빈 칸을 둔다.
            # 직전 시점의 예측을 새 상태의 예측으로 잘못 평가하지 않기 위해서다.
            egopred_list.append(None)
            tarpred_list.append(None)

            mdn_tarpred_list.append(None)
            candidate_sets.append(None)
            candidate_masks.append(None)
            chosen_indices.append(None)
            conditioned_predictions.append(None)

            #* 실제 적용된 제어와 두 차량의 새 상태를 Representation 입력에 반영한다.
            history.push(
                ego_sim_state, tar_sim_state, ego_sim_state.u.u_a,
                tar_sim_state.lookahead.curvature,
            )
            
            plan_step += 1
            if plan_step == gen_cfg.horizon:
                active_candidate, active_prediction = None, None
            print(f"Current time: {round(ego_sim_state.t, 2)}")


    # 기존 GP 코드 (보존): predictor 유무에 따라 EvalData/SimData로 저장했다.
    # if predictor_class:
    #     scenario_sim_data = EvalData(scenario, len(egost_list), egost_list,
    #                                  tarst_list, egopred_list, tarpred_list, gp_tarpred_list)
    # else:
    #     scenario_sim_data = SimData(scenario, len(egost_list), egost_list,
    #                                 tarst_list, egopred_list, tarpred_list)
    # pickle_write(scenario_sim_data, os.path.join(gp_dir, 'testcurve.pkl'))

    # EvalData의 tar_gp_pred는 기존 GP 코드의 필드명이다. 여기에는 MDN 예측을 저장한다.
    scenario_sim_data = EvalData(
        scenario, len(egost_list), egost_list, tarst_list,
        egopred_list, tarpred_list, tar_gp_pred=mdn_tarpred_list,
    )
    # MDN 추가: MPCC에 사용한 단일 모드와 별도로 후보별 전체 mode를 보존한다.
        # NLL/minADE/minFDE처럼 mode 전체가 필요한 평가는 이 값을 읽는다.
    scenario_sim_data.mdn_candidate_sets = candidate_sets
    scenario_sim_data.mdn_candidate_masks = candidate_masks
    scenario_sim_data.mdn_chosen_indices = chosen_indices
    scenario_sim_data.mdn_conditioned_predictions = conditioned_predictions

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    pickle_write(scenario_sim_data, str(OUTPUT_PATH))
    # 기존 GP 코드 (보존): smoothPlotResults(scenario_sim_data, speedup=1.6, close_loop=False)
    # MDN 추가: 평가 결과 저장은 화면 입력 없이 끝나며, PLOT=True에서만 재생한다.
    if PLOT:
        smoothPlotResults(scenario_sim_data, speedup=1.6, close_loop=False)


if __name__ == '__main__':
    main()
