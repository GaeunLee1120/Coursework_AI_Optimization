#!/usr/bin/env python3
#!!!! 수정 필요
#! MDN을 위해 추가 수정됨: 동일한 scenario를 policy별로 복제
import copy
import multiprocessing as mp
from collections import deque

import numpy as np
from barcgp.dynamics.models.model_types import DynamicBicycleConfig
from barcgp.common.pytypes import VehicleActuation, VehicleState, BodyLinearVelocity, ParametricPose
from barcgp.common.utils.file_utils import *
from barcgp.common.utils.scenario_utils import SimData, ScenarioGenParams, ScenarioGenerator
from barcgp.controllers.MPCC_H2H_approx import MPCC_H2H_approx
from barcgp.simulation.dynamics_simulator import DynamicsSimulator
from barcgp.h2h_configs import *
from barcgp.common_control import run_pid_warmstart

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

total_runs = 500

# 기존 GP 코드
# policy_name = 'aggressive_blocking'
# policy_dir = os.path.join(train_dir, policy_name)

#! MDN을 위해 추가 수정됨 !
OPPONENT_POLICIES = (
    ('no_blocking', None),
    ('aggressive_blocking', 'aggressive_blocking'),
    ('only_left', 'only_left'),
    ('only_right', 'only_right'),
)

track_types = ['curve', 'chicane']
T = 20


def main(args=None):
    t = 0  # Initial time increment
    '''
    Collect the actual data
    '''
    scen_params = ScenarioGenParams(types=track_types, egoMin=egoMin, egoMax=egoMax, tarMin=tarMin,
                                    tarMax=tarMax,
                                    width=width)
    scen_gen = ScenarioGenerator(scen_params)

    #! MDN을 위해 추가 수정됨: 전체 rollout을 opponent policy별로 균등 배분
    if total_runs % len(OPPONENT_POLICIES) != 0:
        raise ValueError('total_runs must be divisible by the number of opponent policies')

    scenarios_per_policy = total_runs // len(OPPONENT_POLICIES)
    process_pool = mp.Pool(processes=8)
    params = []

    # 기존 GP 코드
    # for i in range(total_runs):
    #     params.append((dt, t, N, scen_gen.genScenario(), i))

    #! MDN을 위해 추가 수정됨: 동일한 scenario에서 각 opponent policy를 균등 실행
    for episode_id in range(scenarios_per_policy):
        scenario = scen_gen.genScenario()
        for policy_label, policy_arg in OPPONENT_POLICIES:
            params.append((dt, t, N, copy.deepcopy(scenario), episode_id, policy_label, policy_arg))

    process_pool.starmap(runSimulation, params)
    process_pool.close()
    process_pool.join()


# 기존 GP 코드
# def runSimulation(dt, t, N, scenario, id):
#     print('Sim', id)

#! MDN을 위해 추가 수정됨: opponent policy와 저장용 label을 인자로 전달
def runSimulation(dt, t, N, scenario, episode_id, policy_label, policy_arg):
    print('Sim', episode_id, policy_label)
    track_obj = scenario.track

    ego_dynamics_simulator = DynamicsSimulator(t, ego_dynamics_config, track=track_obj)
    tar_dynamics_simulator = DynamicsSimulator(t, tar_dynamics_config, track=track_obj)

    tv_history, ego_history, _, ego_sim_state, tar_sim_state, egost_list, tarst_list = run_pid_warmstart(
        scenario, ego_dynamics_simulator, tar_dynamics_simulator, n_iter=n_iter, t=t)

    mpcc_ego_controller = MPCC_H2H_approx(ego_dynamics_simulator.model, track_obj, mpcc_ego_params, name="mpcc_h2h_ego")
    mpcc_ego_controller.initialize()
    mpcc_ego_controller.set_warm_start(*ego_history)

    mpcc_tv_controller = MPCC_H2H_approx(tar_dynamics_simulator.model, track_obj, mpcc_tv_params, name="mpcc_h2h_tv")
    mpcc_tv_controller.initialize()
    mpcc_tv_controller.set_warm_start(*tv_history)

    egopred_list = [None] * n_iter
    tarpred_list = [None] * n_iter

    ego_prediction, tar_prediction = None, None
    done = False
    while ego_sim_state.t < T and not done:
        if tar_sim_state.p.s >= 1.9 * scenario.length or ego_sim_state.p.s >= 1.9 * scenario.length:
            break
        else:
            # update control inputs
            # 기존 GP 코드
            # info, b, exitflag = mpcc_tv_controller.step(tar_sim_state, tv_state=ego_sim_state, tv_pred=ego_prediction, policy=policy_name)

            #! MDN을 위해 추가 수정됨: 지정된 behavior로 opponent MPCC 실행
            info, b, exitflag = mpcc_tv_controller.step(
                tar_sim_state,
                tv_state=ego_sim_state,
                tv_pred=ego_prediction,
                policy=policy_arg,
            )
            if not info["success"]:
                if not exitflag == 0:
                    # 기존 GP 코드
                    # print(f"{id} infeasible", exitflag)

                    #! MDN을 위해 추가 수정됨: policy label도 함께 출력
                    print(f"{episode_id} {policy_label} infeasible", exitflag)
                    done = True
                    break
            info, b, exitflag = mpcc_ego_controller.step(ego_sim_state, tv_state=tar_sim_state, tv_pred=tar_prediction)
            if not info["success"]:
                pass
                # print(f"{id} infeasible")
                # return

            # step forward
            tar_prediction = mpcc_tv_controller.get_prediction().copy()
            tar_prediction.t = tar_sim_state.t
            tar_prediction.xy_cov = np.repeat(np.diag([0.001, 0.001])[np.newaxis, :, :], 11, axis=0)
            tar_dynamics_simulator.step(tar_sim_state)
            track_obj.update_curvature(tar_sim_state)

            ego_prediction = mpcc_ego_controller.get_prediction().copy()
            ego_prediction.t = ego_sim_state.t
            ego_prediction.xy_cov = np.repeat(np.diag([0.001, 0.001])[np.newaxis, :, :], 11, axis=0)
            ego_dynamics_simulator.step(ego_sim_state)

            # log states
            egost_list.append(ego_sim_state.copy())
            tarst_list.append(tar_sim_state.copy())
            egopred_list.append(ego_prediction)
            tarpred_list.append(tar_prediction)
            # print('Current time', ego_sim_state.t)

    scenario_sim_data = SimData(scenario, len(egost_list), egost_list, tarst_list, egopred_list, tarpred_list)

    # 기존 GP 코드
    # root_dir = os.path.join(policy_dir, scenario.track_type)
    # create_dir(path=root_dir)
    # pickle_write(scenario_sim_data, os.path.join(root_dir, str(id) + '.pkl'))

    #! MDN을 위해 추가 수정됨: 기존 SimData를 policy별 디렉터리에 저장
    root_dir = os.path.join(train_dir, policy_label, scenario.track_type)
    create_dir(path=root_dir)
    pickle_write(scenario_sim_data, os.path.join(root_dir, str(episode_id) + '.pkl'))


if __name__ == '__main__':
    main()
