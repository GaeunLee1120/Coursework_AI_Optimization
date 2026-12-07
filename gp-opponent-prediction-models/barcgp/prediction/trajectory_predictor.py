from barcgp.common.pytypes import VehicleState, VehiclePrediction, VehicleActuation, ParametricPose, BodyLinearVelocity
from abc import abstractmethod
from matplotlib import pyplot as plt

import numpy as np
import copy
from typing import List
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import sys

# GP imports
import gc
import torch, gpytorch
from barcgp.visualization.barc_plotter_qt import BarcFigure
from barcgp.prediction.original.gpytorch_models import MultitaskGPModelApproximate, MultitaskGPModel, \
    IndependentMultitaskGPModelApproximate, ExactGPModel
from barcgp.prediction.original.gp_controllers import GPControllerTrained
from barcgp.common.tracks.radius_arclength_track import RadiusArclengthTrack

from barcgp.h2h_configs import nl_mpc_params, N
from barcgp.dynamics.models.model_types import DynamicBicycleConfig
from barcgp.simulation.dynamics_simulator import DynamicsSimulator
# 2026-12-07 coursework용 수정: 사용하지 않는 NL_MPC import를 제거해 없는 모듈을 불러오는 오류 방지.
from barcgp.controllers.utils.controllerTypes import *


# MDN 추가: 학습 때 사용한 후보 좌표 순서와 추론용 체크포인트 로더를 재사용한다.
from barcgp.prediction.mdn_controller import MDNControllerTrained


class BasePredictor():
    '''
    Base class for trajectory predictors

    Implements basic logic in _add_predictor, _restart_predictor, and _destroy_predictor that will suffice for most prediction setups

    General format is to provide
        env_state - a dictionary with keys that correspond to names of vehicles and values that correspond to the current estimated state of the vehicle
        t - the current time.

    The timestamp of the measurements in env_state is ignored by this class
        - when checking if a predictor is outdated it checks how long it has been since data appeared for a named vehicle
        - because of this, repeatedly supplying outdated data can cause unexpected behavior

    Additionally, no state estimation / filtering of provided vehicle states is performed (by default) - this must be implemented in a subclass or elsewhere if desired.
    '''

    def __init__(self, N=10, track: RadiusArclengthTrack = None, interval=0.1, startup_cycles=5, clear_timeout=1, destroy_timeout=5,  cov: float = 0):
        self.N = N
        self.track = track
        self.dt = interval
        self.startup_cycles_needed = startup_cycles
        self.cov = cov
        self.startup_cycles_done = dict()  # startup cycles completed for a particular vehicle name
        self.predictions = dict()  # predictions for each vehicle - should be either None or a VehicleCoords object with array-valued fields
        self.memory_dict = dict()  # optional dict for storing memory related to a vehicle in, e.g. for state estimation
        self.last_update = dict()  # dict for storing last time each channel was updated

        self.clear_timeout = clear_timeout  # allowed time without measurements before a named vehicle predictor is reset
        self.destroy_timeout = destroy_timeout  # allowed time without measurements before a named vehicle predictor is destroyed
        return

    def plot(self, fig: BarcFigure, t, update_vehicles=False) -> None:
        '''
        Helper function to plot all predictions on a BarcFigure instance

        if update_vehicles is True, the vehicle states and their predictions will be updated
        otherwise only the predictions will be updated

        This will not redraw the figure
        '''
        for vehicle_name in self.predictions.keys():
            if self.predictions[vehicle_name] is None: continue

            fig.update_vehicle_prediction(vehicle_name, pred_data=self.predictions[vehicle_name])
            if update_vehicles:
                if self.last_env_state[vehicle_name] is None: continue
                fig.update_vehicle_state(vehicle_name, est_data=self.last_env_state[vehicle_name])
        return

    def update(self, env_state, t):
        self.last_env_state = env_state.copy()
        self._update_env_state(env_state, t)
        self._check_stale_vehicles(env_state, t)

        return self.predictions

    def _update_env_state(self, env_state, t):
        '''
        Updates all predictors for which data is available
        '''
        for vehicle_name in env_state.keys():
            self.last_update[vehicle_name] = t
            vehicle_state = env_state[vehicle_name]

            if vehicle_name not in self.predictions.keys():
                self._add_predictor(vehicle_name, vehicle_state, t)

            elif t - self.last_update[vehicle_name] > self.clear_timeout:
                self._restart_predictor(vehicle_name, vehicle_state, t)

            else:
                self._update_predictor(vehicle_name, vehicle_state, t)
        return

    # def _check_stale_vehicles(self, env_state, t):
    #     '''
    #     Remove predictors that haven't shown up in a long time
    #     '''
    #     missing_names = set(self.predictions).difference(set(env_state))
    #     for mn in missing_names:
    #         if t - self.last_update[mn] > self.destroy_timeout:
    #             self._destroy_predictor(vehicle_name)

    def _add_predictor(self, vehicle_name, vehicle_state, t):
        self.predictions[vehicle_name] = None
        self._restart_predictor(vehicle_name, vehicle_state, t)
        return

    def _restart_predictor(self, vehicle_name, vehicle_state, t):
        self.startup_cycles_done[vehicle_name] = 0
        self.memory_dict[vehicle_name] = None
        self._update_predictor(vehicle_name, vehicle_state, t)
        return

    @abstractmethod
    def _update_predictor(self, vehicle_name, vehicle_state, t):
        self.predictions[vehicle_name] = self.get_prediction(vehicle_state)
        return

    @abstractmethod
    def get_prediction(self, ego_state: VehicleState, target_state: VehicleState,
                       ego_prediction: VehiclePrediction, tar_prediction=None):
        return

    def _destroy_predictor(self, vehicle_name):
        self.startup_cycles_done.pop(vehicle_name)
        self.predictions.pop(vehicle_name)
        self.memory_dict.pop(vehicle_name)
        self.last_update.pop(vehicle_name)
        return

#!###############################################################
#! MDN Predictor 클래스 추가
#!###############################################################
# 상대의 가능한 미래 궤적 하나 (그 모드의 확률 + Vehicle Prediction)
@dataclass
class OpponentModePrediction:
    probability: float
    prediction: VehiclePrediction


# ego 후보 궤적 하나에 대한 예측 결과 (ego 후보 + 상대 모드 여러 개)
@dataclass
class CandidateConditionedPrediction:
    candidate: np.ndarray
    opponent_modes: List[OpponentModePrediction]

# 실제 예측을 실행하고 변환하는 클래스 (입력 준비 -> MDN 추론 -> 상대의 가능한 미래 궤적 하나 + EGO 후보 궤적 하나에 대한 예측 결과)
class MDNPredictor(BasePredictor):
    def __init__(
        self,
        N: int,
        track: RadiusArclengthTrack,
        checkpoint_path: str,
        device: str = "cpu",
        cov_factor: float = 1.0,
    ):
        super().__init__(N=N, track=track)
        self.cov_factor = cov_factor

        # MDN 추가: 저장된 설정으로 학습 당시의 Representation을 복원한다.
        # source_codes는 GP 저장소의 형제 폴더이므로 import 경로를 연결한다.
        workspace = Path(__file__).resolve().parents[3]
        if str(workspace) not in sys.path:
            sys.path.insert(0, str(workspace))
        from source_codes.representation import Representation

        with open(checkpoint_path, "rb") as file:
            checkpoint = torch.load(file, map_location="cpu", weights_only=True)
        rep_config = SimpleNamespace(**checkpoint["representation_config"])
        representation = Representation(
            rep_config, z_dim=checkpoint["representation_input_dim"]
        )
        self.mdn = MDNControllerTrained(
            checkpoint_path=checkpoint_path,
            representation=representation,
            device=device,
        )
        self.horizon = checkpoint["config"]["horizon"]
        if self.horizon < self.N - 1:
            raise ValueError("MDN horizon must cover N-1 future simulator points")

    def _as_vehicle_prediction(self, target_state, mean, scales):
        """한 모드의 미래 [H,2]를 현재점 포함 길이 H+1의 예측으로 변환."""
        length = self.horizon + 1
        s = np.concatenate(([target_state.p.s], mean[:, 0]))
        x_tran = np.concatenate(([target_state.p.x_tran], mean[:, 1]))

        # MDN은 위치만 예측한다. 미래 차체 방향은 트랙 접선(e_psi=0)으로 근사한다.
        e_psi = np.zeros(length)
        e_psi[0] = target_state.p.e_psi
        global_pose = [self.track.local_to_global((si, xi, ei))
                       for si, xi, ei in zip(s, x_tran, e_psi)]

        # 독립 Gaussian 두 좌표의 분산을 대각 공분산으로 놓는다.
        sey_cov = np.zeros((length, 2, 2))
        sey_cov[1:, 0, 0] = scales[:, 0] ** 2
        sey_cov[1:, 1, 1] = scales[:, 1] ** 2
        pred = VehiclePrediction(
            t=target_state.t,
            s=s, x_tran=x_tran, e_psi=e_psi,
            x=np.asarray([p[0] for p in global_pose]),
            y=np.asarray([p[1] for p in global_pose]),
            psi=np.asarray([p[2] for p in global_pose]),
            sey_cov=sey_cov,
        )
        pred.track_cov_to_local(self.track, length, self.cov_factor)
        return pred

    def get_candidate_predictions(
        self,
        ego_state: VehicleState,
        target_state: VehicleState,
        ego_candidates: np.ndarray,
        interaction_history,
    ) -> List[CandidateConditionedPrediction]:
        """후보 C개마다 K개의 상대 궤적과 그 확률을 반환한다."""

        if interaction_history is None:
            raise ValueError("MDN prediction needs current interaction_history [M, 9]")

        # MDN 추가: Generation은 현재점을 제외한 미래 [C,H,2]를 이미 반환한다.
        candidate_array = np.asarray(ego_candidates, dtype=np.float32)
        if candidate_array.ndim != 3 or candidate_array.shape[1:] != (self.horizon, 2):
            raise ValueError("ego_candidates must have Generation shape [C, horizon, 2]")
        if len(candidate_array) == 0:
            raise ValueError("ego_candidates must contain at least one plan")

        candidates = torch.from_numpy(candidate_array).unsqueeze(0)
        history = torch.as_tensor(interaction_history, dtype=torch.float32)

        if history.ndim != 2 or history.shape[1] != self.mdn.representation.z_dim:
            raise ValueError("interaction_history must have shape [M, representation_input_dim]")

        history = history.unsqueeze(0)
        opponent_current = torch.tensor(
            [[target_state.p.s, target_state.p.x_tran]], dtype=torch.float32
        )

        probabilities, means, scales = self.mdn.predict_modes(
            history, candidates, opponent_current
        )

        probabilities = probabilities[0].cpu().numpy()
        means = means[0].cpu().numpy()
        scales = scales[0].cpu().numpy()

        # MDN 추가: 전체 모드를 보존하고 기존 단일 궤적 호출에서는 최대 확률 모드를 선택한다.
        results = []
        for c, candidate in enumerate(candidate_array):
            modes = [
                OpponentModePrediction(
                    probability=float(probabilities[c, k]),
                    prediction=self._as_vehicle_prediction(
                        target_state, means[c, k], scales[c, k]
                    ),
                )
                for k in range(probabilities.shape[1])
            ]
            results.append(CandidateConditionedPrediction(candidate, modes))
        return results

    def get_prediction(
        self,
        ego_state: VehicleState,
        target_state: VehicleState,
        ego_prediction: np.ndarray,
        tar_prediction=None,
        interaction_history=None,
    ) -> VehiclePrediction:

        """
        단일 Generation 후보 [H,2]를 기존 시뮬레이터 예측 형식으로 반환한다.
        한 후보의 K개 mode 중 확률이 가장 높은 mode를 반환한다.
        """

        conditioned = self.get_candidate_predictions(
            ego_state=ego_state,
            target_state=target_state,
            ego_candidates=[ego_prediction],
            interaction_history=interaction_history,
        )[0]

        top_mode = max(
            conditioned.opponent_modes,
            key=lambda mode: mode.probability,
        )
        return top_mode.prediction

#!###############################################################
#!###############################################################


# class ConstantVelocityPredictor(BasePredictor):
#     '''
#     extrapolates a line from current position using current linear velocity

#     Does not implement state estimation or startup cycles - predicts directly off of passed state.
#     '''

#     def get_prediction(self, ego_state: VehicleState, target_state: VehicleState,
#                        ego_prediction: VehiclePrediction, tar_prediction=None):
#         target_state.update_global_velocity_from_body()
#         t = target_state.t
#         x = target_state.x.x
#         y = target_state.x.y
#         v_x = target_state.v_x
#         v_y = target_state.v_y

#         t_list = np.zeros((self.N))
#         x_list = np.zeros((self.N))
#         y_list = np.zeros((self.N))

#         for i in range(self.N):
#             x_list[i] = x
#             y_list[i] = y
#             t_list[i] = t
#             t += self.dt
#             x += self.dt * v_x
#             y += self.dt * v_y

#         pred = VehiclePrediction(t=target_state.t, x=x_list, y=y_list, psi=[target_state.e.psi]*self.N) # add same psi
#         pred.xy_cov = np.repeat(np.diag([self.cov, self.cov])[np.newaxis, :, :], self.N, axis=0)
#         return pred


# class ConstantAngularVelocityPredictor(BasePredictor):
#     '''
#     extrapolates a curved line from current position using linear and angular velocity
#     '''

#     def get_prediction(self, ego_state: VehicleState, target_state: VehicleState,
#                        ego_prediction: VehiclePrediction, tar_prediction=None):
#         target_state.update_global_velocity_from_body()
#         t = target_state.t
#         x = target_state.x.x
#         y = target_state.x.y
#         v_x = target_state.v_x
#         v_y = target_state.v_y
#         psidot = target_state.w.w_psi
#         psi = target_state.e.psi

#         t_list = np.zeros((self.N))
#         x_list = np.zeros((self.N))
#         y_list = np.zeros((self.N))
#         psi_list = np.zeros((self.N))

#         delta_psi = 0
#         for i in range(self.N):
#             x_list[i] = x
#             y_list[i] = y
#             t_list[i] = t
#             psi_list[i] = psi
#             t += self.dt
#             x += self.dt * (v_x * np.cos(delta_psi) - v_y * np.sin(delta_psi))
#             y += self.dt * (v_y * np.cos(delta_psi) + v_x * np.sin(delta_psi))


#             delta_psi += self.dt * psidot
#             psi += self.dt * psidot

#         pred = VehiclePrediction(t=target_state.t, x=x_list, y=y_list, psi=psi_list)
#         pred.xy_cov = np.repeat(np.diag([self.cov, self.cov])[np.newaxis, :, :], self.N, axis=0)
#         return pred

# class NoPredictor(BasePredictor):
#     """
#     Actually predicts nothing.
#     """
#     def __init__(self, N:int):
#         super(NoPredictor, self).__init__(N)

#     def get_prediction(self, ego_state: VehicleState, target_state: VehicleState,
#                        ego_prediction: VehiclePrediction, tar_prediction=None):
#         return VehiclePrediction()

# class MPCPredictor(BasePredictor):
#     """
#     Just passes through the target vehicle prediction.
#     """
#     def __init__(self, N:int):
#         super(MPCPredictor, self).__init__(N)

#     def get_prediction(self, ego_state: VehicleState, target_state: VehicleState,
#                        ego_prediction: VehiclePrediction, tar_prediction=None):
#         return tar_prediction


# class NLMPCPredictor(BasePredictor):
#     def __init__(self, N:int, track : RadiusArclengthTrack, cov: float = 0, v_ref : int = 1.9):
#         super(NLMPCPredictor, self).__init__(N, track)
#         self.cov = cov
#         self.v_ref = v_ref

#     def set_warm_start(self):
#         self.cl_dynamics_config = DynamicBicycleConfig(dt=self.dt, model_name='dynamic_bicycle_cl',
#                                                        wheel_dist_front=0.13, wheel_dist_rear=0.13)
#         self.cl_dynamics_simulator = DynamicsSimulator(0, dynamics_config=self.cl_dynamics_config, track=self.track)

#         nl_mpc_params.vectorize_constraints()

#         self.nl_mpc_controller = NL_MPC(self.cl_dynamics_simulator.model, self.track, nl_mpc_params)
#         state_ref = np.tile(np.array([self.v_ref, 0, 0, 0, 0, 0]), (N + 1, 1))  # vref = 2.0
#         self.nl_mpc_controller.set_x_ref(state_ref)
#         self.nl_mpc_controller.initialize()

#         state = VehicleState(t=0.0, p=ParametricPose(s=0, x_tran=0, e_psi=0), v=BodyLinearVelocity(v_long=1.2))
#         input = VehicleActuation(u_a=0.0, u_steer=0.0)

#         state_history_tv = [self.cl_dynamics_simulator.model.state2qu(state)[0] for _ in range(N+1)]
#         input_history_tv = [self.cl_dynamics_simulator.model.input2u(input) for _ in range(N)]
#         self.nl_mpc_controller.set_warm_start(np.array(state_history_tv), np.array(input_history_tv))

#     # def set_warm_start(self, state_history_vehiclestates : List[VehicleState], input_history_vehiclestates : List[VehicleActuation]):
#     #     self.cl_dynamics_config = DynamicBicycleConfig(dt=self.dt, model_name='dynamic_bicycle_cl',
#     #                                                    wheel_dist_front=0.13, wheel_dist_rear=0.13)
#     #     self.cl_dynamics_simulator = DynamicsSimulator(0, dynamics_config=self.cl_dynamics_config, track=self.track)
#     #
#     #     nl_mpc_params.vectorize_constraints()
#     #
#     #     self.nl_mpc_controller = NL_MPC(self.cl_dynamics_simulator.model, self.track, nl_mpc_params)
#     #     state_ref = np.tile(np.array([self.v_ref, 0, 0, 0, 0, 0]), (N + 1, 1))  # vref = 2.0
#     #     self.nl_mpc_controller.set_x_ref(state_ref)
#     #     self.nl_mpc_controller.initialize()
#     #
#     #     state_history_tv = [self.cl_dynamics_simulator.model.state2qu(state)[0] for state in state_history_vehiclestates]
#     #     input_history_tv = [self.cl_dynamics_simulator.model.input2u(input) for input in input_history_vehiclestates]
#     #     self.nl_mpc_controller.set_warm_start(np.array(state_history_tv), np.array(input_history_tv))

#     def get_prediction(self, ego_state: VehicleState, target_state: VehicleState,
#                        ego_prediction: VehiclePrediction, tar_prediction=None):
#         self.nl_mpc_controller.step(target_state, env_state=None)
#         pred = self.nl_mpc_controller.get_prediction().copy()
#         pred.s = pred.s[:self.N]
#         pred.xy_cov = np.repeat(np.diag([self.cov, self.cov])[np.newaxis, :, :], self.N, axis=0)
#         return pred


class GPPredictor(BasePredictor):
    def __init__(self, N: int, track : RadiusArclengthTrack, policy_name: str, use_GPU: bool, M: int, model=None, cov_factor: float = 1):
        super(GPPredictor, self).__init__(N, track)
        gc.collect()
        torch.cuda.empty_cache()
        # TODO: implement map from policy -> GP model
        self.gp = GPControllerTrained(policy_name, use_GPU, model)
        self.M = M  # number of samples
        self.cov_factor = cov_factor

    def get_prediction(self, ego_state: VehicleState, target_state: VehicleState,
                       ego_prediction: VehiclePrediction, tar_prediction=None):
        pred = self.gp.get_true_prediction_par(ego_state, target_state, ego_prediction, self.track, self.M)
        # fill in covariance transformation to x,y
        pred.track_cov_to_local(self.track, self.N, self.cov_factor)
        return pred


