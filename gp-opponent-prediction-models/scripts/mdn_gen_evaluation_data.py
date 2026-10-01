#!/usr/bin/env python3
"""
같은 시나리오에서 MDN과 기존 GP/CAV/NLMPC 예측기를 실행한다.
"""

import copy
import random
import sys
from pathlib import Path
from types import SimpleNamespace

# Allow direct execution from scripts/ without installing barcgp.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from barcgp.common.utils.file_utils import eval_dir, gp_dir, pickle_write
from barcgp.common.utils.scenario_utils import EvalData, ScenarioGenParams, ScenarioGenerator
from barcgp.controllers.MPCC_H2H_approx import MPCC_H2H_approx
from barcgp.simulation.dynamics_simulator import DynamicsSimulator
from barcgp.h2h_configs import *
from barcgp.prediction.trajectory_predictor import (
    ConstantAngularVelocityPredictor, GPPredictor, MDNPredictor, NLMPCPredictor,
)
from barcgp.common_control import run_pid_warmstart
from barcgp.mdn_config import GenConfig, MDN_HISTORY

# MDN 추가: Generation과 HistoryBuffer는 GP 저장소의 형제 폴더에 있다.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from source_codes.generation import Generation
from source_codes.information import HistoryBuffer


# 평가 설정: 모든 예측기가 이 값을 공유한다.
TOTAL_RUNS = 100
SEED = 0
T = 20
TRACK_TYPES = ('curve', 'chicane')  # 학습 데이터 생성과 같은 트랙
# GP baseline도 이 정책으로 학습된 가중치가 있어야 함께 평가할 수 있다.
POLICY = 'aggressive_blocking'  # no_blocking / aggressive_blocking / only_left / only_right
CHECKPOINT_PATH = Path(gp_dir) / 'mdn_checkpoint.pt'
GP_HISTORY = 50  # 원래 GP 예측기의 history 길이는 그대로 사용한다.


def make_predictors():
    """기존 GP/CAV/NLMPC 비교 목록에 MDN을 추가한다."""
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f'학습된 MDN 체크포인트가 없습니다: {CHECKPOINT_PATH}')
    use_gpu = torch.cuda.is_available()
    # 기존 GP 비교: GP2, GP1, GP_5 / CAV 세 설정 / NLMPC 세 설정.
    predictors = {
        'GP2': GPPredictor(N, None, POLICY, use_gpu, GP_HISTORY, cov_factor=np.sqrt(2)),
        'GP1': GPPredictor(N, None, POLICY, use_gpu, GP_HISTORY, cov_factor=1),
        'GP_5': GPPredictor(N, None, POLICY, use_gpu, GP_HISTORY, cov_factor=np.sqrt(0.5)),
        'CAV_01': ConstantAngularVelocityPredictor(N, cov=.01),
        'CAV_005': ConstantAngularVelocityPredictor(N, cov=.005),
        'CAV0': ConstantAngularVelocityPredictor(N, cov=.0),
        'NLMPC_01': NLMPCPredictor(N, None, cov=.01, v_ref=mpcc_tv_params.vx_max),
        'NLMPC_005': NLMPCPredictor(N, None, cov=.005, v_ref=mpcc_tv_params.vx_max),
        'NLMPC0': NLMPCPredictor(N, None, cov=.0, v_ref=mpcc_tv_params.vx_max),
        # MDN 추가: Representation과 MDN을 함께 로드한다. 후보별 모든 상대 mode는
        # 결과 파일에 남기고, 현재 단일 궤적 MPCC에는 최대 확률 mode를 넣는다.
        'MDN': MDNPredictor(N, None, str(CHECKPOINT_PATH), device='cuda' if use_gpu else 'cpu'),
    }
    return predictors


def main():
    if POLICY not in ('no_blocking', 'aggressive_blocking', 'only_left', 'only_right'):
        raise ValueError(f'Unknown opponent policy: {POLICY}')
    np.random.seed(SEED)
    predictors = make_predictors()
    params = ScenarioGenParams(types=list(TRACK_TYPES), egoMin=egoMin, egoMax=egoMax,
                               tarMin=tarMin, tarMax=tarMax, width=width)
    generator = ScenarioGenerator(params)
    for episode_id in range(TOTAL_RUNS):
        scenario = generator.genScenario()
        # MDN 추가: 각 주행 안에서 쓰는 난수가 다음 episode의 시나리오를
        # 바꾸지 않게 생성기 상태를 보관한다.
        next_scenario_rng = np.random.get_state()
        # MDN 추가: 하나의 초기 시나리오를 복사해 모든 예측기에 전달한다.
        # 각 주행이 track/state를 바꿔도 다음 예측기의 시작 조건은 동일하다.
        for name, predictor in predictors.items():
            runSimulation(dt, 0, N, name, predictor, copy.deepcopy(scenario), episode_id)
        np.random.set_state(next_scenario_rng)


def runSimulation(dt, t, N, name, predictor, scenario, episode_id):
    print(f'{name} sim {episode_id} ({scenario.track_type})')
    np.random.seed(SEED + episode_id)
    random.seed(SEED + episode_id)
    track = scenario.track
    predictor.track = track
    ego_simulator = DynamicsSimulator(t, ego_dynamics_config, track=track)
    tar_simulator = DynamicsSimulator(t, tar_dynamics_config, track=track)
    tv_history, ego_history, _, ego, opponent, ego_states, tar_states = run_pid_warmstart(
        scenario, ego_simulator, tar_simulator, n_iter=n_iter, t=t,
    )

    # MDN 추가: 모든 예측기에 같은 후보 추종 MPCC를 쓴다. 그래야 예측기별
    # 승률/충돌 차이에 서로 다른 ego 제어 설정이 섞이지 않는다.
    ego_params = copy.deepcopy(mpcc_ego_params)
    ego_params.Q_xref = 50.0
    ego_mpcc = MPCC_H2H_approx(ego_simulator.model, track, ego_params,
                               name='mdn_eval_ego', track_name=scenario.track_type)
    ego_mpcc.initialize()
    ego_mpcc.set_warm_start(*ego_history)
    tv_mpcc = MPCC_H2H_approx(tar_simulator.model, track, mpcc_tv_params,
                              name='mdn_eval_tv', track_name=scenario.track_type)
    tv_mpcc.initialize()
    tv_mpcc.set_warm_start(*tv_history)
    if isinstance(predictor, NLMPCPredictor):
        predictor.set_warm_start()

    cfg = GenConfig()
    if cfg.dt != dt or (isinstance(predictor, MDNPredictor) and cfg.horizon != predictor.horizon):
        raise ValueError('Generation dt/horizon must match simulator and MDN')
    generation = Generation(cfg)
    # MDN 추가: 같은 episode ID의 난수를 모든 예측기에서 다시 시작한다.
    # 유효 후보가 같을 때 같은 index를 고르며, 선택한 계획은 H스텝 유지한다.
    rng = np.random.default_rng(SEED + episode_id)
    history = None
    if isinstance(predictor, MDNPredictor):
        history = HistoryBuffer(SimpleNamespace(M=MDN_HISTORY,
            z_dim=predictor.mdn.representation.z_dim), track)
        for ego_state, tar_state in zip(ego_states, tar_states):
            history.push(ego_state, tar_state, ego_state.u.u_a,
                         tar_state.lookahead.curvature)
        if not history.is_ready():
            raise ValueError('Warmstart did not fill MDN history')

    ego_preds = [None] * len(ego_states)
    tar_preds = [None] * len(tar_states)
    opponent_preds = [None] * len(tar_states)
    candidate_sets = [None] * len(ego_states)
    candidate_masks = [None] * len(ego_states)
    chosen_indices = [None] * len(ego_states)
    conditioned_predictions = [None] * len(ego_states)
    active_candidate = active_prediction = None
    plan_step = 0
    ego_prediction = tar_prediction = None
    tv_infeasible = ego_infeasible = False
    policy_arg = None if POLICY == 'no_blocking' else POLICY

    while ego.t < T:
        if tar_states[-1].p.s >= 1.9 * scenario.length or ego_states[-1].p.s >= 1.9 * scenario.length:
            break
        new_plan = active_candidate is None
        if new_plan:
            generated = generation.generate_all(ego, track=track)
            chosen = int(rng.choice(np.flatnonzero(generated['mask'])))
            active_candidate = generated['candidates'][chosen]
            plan_step = 0
            # MDN은 후보 선택 시점의 history와 후보 5개로 상대 mode를 예측한다.
            if isinstance(predictor, MDNPredictor):
                conditioned = predictor.get_candidate_predictions(
                    ego, opponent, generated['candidates'], history.get(),
                )
                active_prediction = max(conditioned[chosen].opponent_modes,
                                        key=lambda mode: mode.probability).prediction

        if isinstance(predictor, MDNPredictor):
            tv_pred = active_prediction
        else:
            # 기존 GP/CAV/NLMPC 호출: 각 예측기의 원래 입력 형식을 유지한다.
            ego_plan = ego_mpcc.get_prediction()
            tv_pred = None if ego_plan.x is None else predictor.get_prediction(
                ego, opponent, ego_plan, tar_prediction,
            )

        info, _, _ = tv_mpcc.step(opponent, tv_state=ego,
                                  tv_pred=ego_prediction, policy=policy_arg)
        if not info['success']:
            tv_infeasible = True
            break
        info, _, _ = ego_mpcc.step(ego, tv_state=opponent, tv_pred=tv_pred,
                                   reference_trajectory=active_candidate,
                                   reference_step=plan_step)
        if not info['success']:
            ego_infeasible = True
            break

        # 예측을 계산한 상태 index에 저장한다. MDN의 오래된 예측을 이후 시점의
        # 새 예측으로 평가하지 않도록 MDN 전체 mode는 새 계획 시점에만 기록한다.
        if tv_pred is not None and (new_plan or not isinstance(predictor, MDNPredictor)):
            opponent_preds[-1] = tv_pred.copy()
        if isinstance(predictor, MDNPredictor) and new_plan:
            candidate_sets[-1] = generated['candidates']
            candidate_masks[-1] = generated['mask']
            chosen_indices[-1] = chosen
            conditioned_predictions[-1] = conditioned

        tar_prediction = tv_mpcc.get_prediction().copy()
        tar_prediction.t = opponent.t
        tar_preds[-1] = tar_prediction
        tar_simulator.step(opponent)
        track.update_curvature(opponent)
        ego_prediction = ego_mpcc.get_prediction().copy()
        ego_prediction.t = ego.t
        ego_preds[-1] = ego_prediction
        ego_simulator.step(ego)
        ego_states.append(ego.copy())
        tar_states.append(opponent.copy())
        ego_preds.append(None)
        tar_preds.append(None)
        opponent_preds.append(None)
        candidate_sets.append(None)
        candidate_masks.append(None)
        chosen_indices.append(None)
        conditioned_predictions.append(None)
        if history is not None:
            history.push(ego, opponent, ego.u.u_a, opponent.lookahead.curvature)
        plan_step += 1
        if plan_step == cfg.horizon:
            active_candidate = active_prediction = None

    result = EvalData(scenario, len(ego_states), ego_states, tar_states,
                      ego_preds, tar_preds, opponent_preds,
                      tv_infeasible=tv_infeasible, ego_infeasible=ego_infeasible)
    if isinstance(predictor, MDNPredictor):
        # MDN 추가: NLL/minADE 등에 필요한 모든 mode와 실행 후보 index를 보존한다.
        result.mdn_candidate_sets = candidate_sets
        result.mdn_candidate_masks = candidate_masks
        result.mdn_chosen_indices = chosen_indices
        result.mdn_conditioned_predictions = conditioned_predictions
    output = Path(eval_dir) / POLICY / scenario.track_type / name / f'{episode_id}.pkl'
    output.parent.mkdir(parents=True, exist_ok=True)
    pickle_write(result, str(output))


if __name__ == '__main__':
    main()
