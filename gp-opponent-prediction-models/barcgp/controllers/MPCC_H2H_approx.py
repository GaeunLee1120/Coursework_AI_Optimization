#!/usr/bin python3
import warnings
from typing import List

import numpy as np

import casadi as ca

import os
import pathlib
import tempfile
import time
import hashlib
from types import SimpleNamespace

# 2026-12-07 coursework용 수정: FORCESPRO 의존성을 acados 모델·솔버로 교체.
from acados_template import AcadosModel, AcadosOcp, AcadosOcpSolver
from acados_template import ocp_get_default_cmake_builder

from barcgp.dynamics.models.dynamics_models import CasadiDynamicsModel
from barcgp.common.pytypes import VehicleState, VehicleActuation, VehiclePrediction
from barcgp.dynamics.models.obstacle_types import RectangleObstacle

from barcgp.controllers.abstract_controller import AbstractController
from barcgp.controllers.utils.controllerTypes import MPCCApproxFullModelParams


class MPCC_H2H_approx(AbstractController):
    """
    Using MPCC Lag and contouring approximation!
    """
    # 2026-12-07 coursework용 수정: 같은 설정의 솔버와 동역학 함수를 에피소드 간 재사용.
    _solver_cache = {}

    def __init__(self, dynamics, track, control_params=MPCCApproxFullModelParams(), name=None, track_name=None):

        assert isinstance(dynamics, CasadiDynamicsModel)
        self.all_tracks = control_params.all_tracks
        self.dynamics = dynamics

        self.track = track
        self.track_name = track_name

        self.dt = control_params.dt
        self.n = control_params.n
        self.d = control_params.d

        self.slack = control_params.slack
        # Obstacle slack
        self.Q_cs = control_params.Q_cs
        self.l_cs = control_params.l_cs
        self.Q_cs_e = control_params.Q_cs_e
        self.l_cs_e = control_params.l_cs_e

        # Track slack and v_long max
        self.Q_ts = control_params.Q_ts
        self.Q_vmax = control_params.Q_vmax
        self.vlong_max_soft = control_params.vlong_max_soft

        self.N = control_params.N

        self.m = self.dynamics.model_config.mass
        self.lf = self.dynamics.model_config.wheel_dist_front
        self.lr = self.dynamics.model_config.wheel_dist_rear

        self.lencar = 0.36  # TODO: change
        self.widthcar = 0.2  # Ratio of car length to width

        # MPCC params
        self.control_params = control_params
        self.N = control_params.N
        self.Ts = control_params.dt
        self.Qc = control_params.Qc
        self.Ql = control_params.Ql
        self.Q_theta = control_params.Q_theta
        self.Q_xref = control_params.Q_xref
        self.R_d = control_params.R_d
        self.R_delta = control_params.R_delta

        # Input Box Constraints
        self.state_ub = control_params.state_ub
        self.state_lb = control_params.state_lb
        self.input_ub = control_params.input_ub
        self.input_lb = control_params.input_lb
        self.input_rate_ub = control_params.input_rate_ub
        self.input_rate_lb = control_params.input_rate_lb

        self.uvars = ['u_a', 'u_delta', 'v_proj']
        if self.slack:
            self.zvars = ['vx', 'vy', 'psidot', 'posx', 'posy', 'psi', 'e_psi', 's', 'x_tran', 'theta', 's_prev', 'u_a',
                          'u_delta', 'v_proj',
                          'u_a_prev', 'u_delta_prev', 'v_proj_prev', 'obs_slack', 'obs_slack_e']
        else:
            self.zvars = ['vx', 'vy', 'psidot', 'posx', 'posy', 'psi', 'e_psi', 's', 'x_tran', 'u_a', 'u_delta',
                          'u_a_prev', 'u_delta_prev']
        if self.slack:
            self.pvars = ['std_x',
                          'std_y',
                          'xref',
                          'xref_scale',
                          's0',
                          'N',
                          'x_tran_obs',
                          's_obs',
                          's_obs_prev',
                          'kp1_0', 'kp1_1', 'kp1_2', 'kp1_3', 'kp1_4', 'kp1_5',
                          'kp2_0', 'kp2_1', 'kp2_2', 'kp2_3', 'kp2_4', 'kp2_5',
                          'kp3_0', 'kp3_1', 'kp3_2', 'kp3_3', 'kp3_4', 'kp3_5',
                          'kp4_0', 'kp4_1', 'kp4_2', 'kp4_3', 'kp4_4', 'kp4_5',
                          'kp5_0', 'kp5_1', 'kp5_2', 'kp5_3', 'kp5_4', 'kp5_5',
                          'track_length',
                          'Qc', 'Ql', 'Q_theta', 'Q_xref', 'R_d', 'R_delta',
                          'r', 'x_ob', 'y_ob', 's', 'psi_ob', 'l_ob', 'w_ob', 'deactivate_ob', 'Q_cs', 'l_cs', 'Q_ts',
                          'Q_vmax', 'Q_cs_e', 'l_cs_e', 'vlong_max_soft']
        else:
            self.pvars = ['xref', 'xt', 'yt', 'psit', 'theta_hat', 'Qc', 'Ql', 'Q_theta', 'Q_xref', 'R_d', 'R_delta', \
                          'r', 'x_ob', 'y_ob', 's', 'psi_ob', 'l_ob', 'w_ob', 'deactivate_ob']

        self.half_width = track.half_width
        # 2026-12-07 coursework용 수정: 단계별 곡률과 중심선 근사 기준을 솔버 입력에 추가.
        self.pvars.append("stage_curvature")
        self.pvars.extend(["reference_s", "reference_x", "reference_y", "reference_psi"])
        self.track_length = track.track_length

        self.num_std_deviations = control_params.num_std_deviations
        self.policy_map = {None: self.no_blocking_policy, "aggressive_blocking": self.aggressive_blocking_policy,
                           "only_left": self.only_left_blocking_policy, "only_right": self.only_right_blocking_policy}

        self.optlevel = control_params.optlevel

        self.solver_dir = control_params.solver_dir

        self.u_prev = np.zeros(self.d)
        self.x_pred = np.zeros((self.N, self.n))
        self.u_pred = np.zeros((self.N, self.d))
        self.x_ws = None
        self.u_ws = None

        self.model = None
        self.options = None
        self.solver = None
        if name is None:
            self.solver_name = 'MPCC_H2H_solver_acados'
        else:
            self.solver_name = name
        self.state_input_prediction = VehiclePrediction()

        self.initialized = False

        self.first = True
        self.theta_prev = []
        self.s_prev = []
        self.n_sol_count = 0

    def initialize(self):
        # 2026-12-07 coursework용 수정: acados 초기화 후 이전 에피소드의 내부 상태 초기화.
        # Existing solver_dir points to FORCESPRO binaries. acados generates its
        # own solver and reuses it for later episodes in the same worker process.
        self._build_solver()
        self.solver.reset()  # A new episode must not inherit old dual variables.
        self.initialized = True

    def get_prediction(self):
        return self.state_input_prediction.copy()

    def set_warm_start(self, x_ws, u_ws):
        if x_ws.shape[0] != self.N or x_ws.shape[1] != self.n:  # TODO: self.N+1
            raise (RuntimeError(
                'Warm start state sequence of shape (%i,%i) is incompatible with required shape (%i,%i)' % (
                    x_ws.shape[0], x_ws.shape[1], self.N, self.n)))
        if u_ws.shape[0] != self.N or u_ws.shape[1] != self.d:
            raise (RuntimeError(
                'Warm start input sequence of shape (%i,%i) is incompatible with required shape (%i,%i)' % (
                    u_ws.shape[0], u_ws.shape[1], self.N, self.d)))

        self.x_ws = x_ws
        self.u_ws = u_ws

    def step(self, ego_state: VehicleState, tv_state: VehicleState, tv_pred: VehiclePrediction = None,
             policy: str = None, logger=None, num_lap=0,
             reference_trajectory=None, reference_step: int = 0):

        # evaluate policy for behavior
        policy = self.policy_map.get(policy)
        ego_state.p.s += self.track_length * num_lap
        tv_state.p.s += self.track_length * num_lap
        if abs((tv_state.p.s + self.track_length) - ego_state.p.s) < abs(tv_state.p.s - ego_state.p.s):
            tv_state.p.s += self.track_length
        elif abs((tv_state.p.s - self.track_length) - ego_state.p.s) < abs(tv_state.p.s - ego_state.p.s):
            tv_state.p.s -= self.track_length
        x_ref_blocking, blocking = policy(ego_state, tv_state)
        x_ref = np.tile(x_ref_blocking, (self.N,))
        xref_scale = max(ego_state.p.s - tv_state.p.s, 0) if tv_state is not None else 0
        speed_refs = None

        # MDN 추가: 선택한 Generation 후보를 일정 구간 유지하며 MPCC의 횡방향
        # 단계별 xref에 연결한다. 후보[0]은 현재가 아닌 다음 시점 t+dt이다.
        if reference_trajectory is not None:
            reference = np.asarray(reference_trajectory)
            if reference.ndim != 2 or reference.shape[1] != 2 or len(reference) == 0:
                raise ValueError("reference_trajectory must have shape [H, 2]")
            if not 0 <= reference_step < len(reference):
                raise ValueError("reference_step must be within the candidate horizon")
            x_ref = np.array([ego_state.p.x_tran] + [
                reference[min(reference_step + i - 1, len(reference) - 1), 1]
                for i in range(1, self.N)
            ])
            # 기존 MPCC의 vlong_max_soft는 속도 상한 비용이다. 후보의 s 차분을
            # 단계별 상한으로 넣어 진행 보상과 함께 종방향 계획을 대략 추종한다.
            speed_refs = []
            for i in range(self.N):
                point = min(reference_step + i, len(reference) - 1)
                previous_s = ego_state.p.s if point == 0 else reference[point - 1, 0]
                speed_refs.append(max(0.0, (reference[point, 0] - previous_s) / self.dt))
            xref_scale = 0.0
            blocking = False

        # Initialize Obstacle List
        obstacle = list()
        # if tv_state is not None and tv_state.t and tv_pred is not None:
        #     # In case where we don't get TV prediction, just tile the first state for full horizon
        #     obstacle = [RectangleObstacle(xc=tv_state.x.x, yc=tv_state.x.y, psi=tv_state.e.psi, s=tv_state.p.s,
        #                                   x_tran=tv_state.p.x_tran,
        #                                   h=self.lencar, w=self.widthcar) for i in range(self.N + 1)]
        # else:
        for _ in range(self.N + 1):
            obstacle.append(RectangleObstacle())
        # if tv_state is not None and tv_state.t:
        #     obstacle[0] = RectangleObstacle(xc=tv_state.x.x, yc=tv_state.x.y, psi=tv_state.e.psi, s=tv_state.p.s,
        #                                   x_tran=tv_state.p.x_tran,
        #                                   h=self.lencar, w=self.widthcar)

        # find out if prediction is parametric, global or both

        # if not blocking, we need to use all predictions! Otherwise, only interested in the current one to avoid
        # crashing
        # if not blocking and tv_pred is not None and tv_pred.t and tv_state.p.s - ego_state.p.s < 4 *self.lencar:
        if tv_pred is not None and tv_pred.t and tv_state is not None and tv_state.t:
            # contains_parametric = tv_pred.s and np.any(tv_pred.s)
            # contains_global = tv_pred.x and np.any(tv_pred.x)
            contains_parametric = np.any(tv_pred.s)
            contains_global = np.any(tv_pred.x)
            offs = 0
            t_ = tv_pred.t
            while t_ < tv_state.t - 0.5*self.dt:
                offs += 1
                t_ += self.dt

            if contains_parametric and contains_global:
                for i, (s, x_tran, x, y, psi) in enumerate(
                        zip(tv_pred.s[offs:offs + self.N], tv_pred.x_tran[offs:offs + self.N],
                            tv_pred.x[offs:offs + self.N], tv_pred.y[offs:offs + self.N],
                            tv_pred.psi[offs:offs + self.N])):
                    if i > self.N:
                        break
                    xy_std = tv_pred.xy_cov[offs:][i] if tv_pred.xy_cov is not None else np.zeros((2, 2))
                    obstacle[i] = RectangleObstacle(xc=x, yc=y, psi=psi, s=s, x_tran=x_tran,
                                                        h=self.lencar, w=self.widthcar,
                                                        std_local_x=self.num_std_deviations * np.sqrt(xy_std[0, 0]),
                                                        std_local_y=self.num_std_deviations * np.sqrt(xy_std[1, 1]))
            elif contains_parametric:
                for i, (s, x_tran, e_psi) in enumerate(zip(tv_pred.s[offs:offs + self.N],
                                                           tv_pred.x_tran[offs:offs + self.N],
                                                           tv_pred.e_psi[offs:offs + self.N])):
                    if i > self.N:
                        break
                    xy_std = tv_pred.xy_cov[offs:][i] if tv_pred.xy_cov is not None else np.zeros((2, 2))
                    global_coord = self.track.local_to_global((s, x_tran, e_psi))
                    obstacle[i] = RectangleObstacle(xc=global_coord[0], yc=global_coord[1], psi=global_coord[2],
                                                        s=s, x_tran=x_tran,
                                                        h=self.lencar, w=self.widthcar,
                                                        std_local_x=self.num_std_deviations * np.sqrt(xy_std[0, 0]),
                                                        std_local_y=self.num_std_deviations * np.sqrt(xy_std[1, 1]))
            elif contains_global:
                # TODO Add local state
                for i, (x, y, psi) in enumerate(
                        zip(tv_pred.x[offs:offs + self.N], tv_pred.y[offs:offs + self.N],
                            tv_pred.psi[offs:offs + self.N])):
                    if i > self.N:
                        break
                    xy_std = tv_pred.xy_cov[offs:][i] if tv_pred.xy_cov is not None else np.zeros((2, 2))
                    obstacle[i] = RectangleObstacle(xc=x, yc=y, psi=psi, h=self.lencar, w=self.widthcar,
                                                        std_local_x=self.num_std_deviations * np.sqrt(xy_std[0, 0]),
                                                        std_local_y=self.num_std_deviations * np.sqrt(xy_std[1, 1]))

        control, info, exitflag = self.solve(
            ego_state, ego_state.p.s, x_ref, xref_scale, obstacle, blocking,
            speed_refs=speed_refs,
        )

        ego_state.u.u_a = control.u_a
        ego_state.p.s -= self.track_length*num_lap
        ego_state.u.u_steer = control.u_steer
        if logger is not None:
            x_vals = []
            for obs in obstacle:
                x_vals.append(obs.xc)
            logger(f"X current: {tv_state.x.x}")
            logger(f"X obs: {x_vals[0]}")
        return info, blocking, exitflag

    def solve(self, state: VehicleState, s0, x_ref: np.array, xref_scale, obstacle: List[RectangleObstacle], blocking,
              speed_refs=None):
        if not self.initialized:
            raise (RuntimeError(
                'MPCC controller is not initialized, run MPCC.initialize() before calling MPCC.solve()'))

        x, _ = self.dynamics.state2qu(state)

        if self.x_ws is None:
            warnings.warn('Initial guess of open loop state sequence not provided, using zeros')
            self.x_ws = np.zeros((self.N, self.n))
        if self.u_ws is None:
            warnings.warn('Initial guess of open loop input sequence not provided, using zeros')
            self.u_ws = np.zeros((self.N, self.d))

        # Set up real-time parameters, warm-start, and key_pts declaration
        parameters = []
        key_pts = []
        current_s = state.p.s
        while current_s < 0: current_s += self.track.track_length
        while current_s >= self.track.track_length: current_s -= self.track.track_length
        if len(self.track.key_pts) < 5:
            for i in range(len(self.track.key_pts)):
                key_pts.append(self.track.key_pts[i])
            while len(key_pts) < 5:
                key_pts.append(key_pts[-1])
        else:
            key_pt_idx_s = np.where(current_s >= self.track.key_pts[:, 3])[0][-1] - 1
            if key_pt_idx_s == -1:
                key_pt_idx_s = len(self.track.key_pts) - 1
            difference = max(0, (key_pt_idx_s + 4) - (len(self.track.key_pts) - 1))
            difference_ = difference
            while difference > 0:
                key_pts.append(self.track.key_pts[difference_ - difference])
                difference -= 1
            for i in range(5 - len(key_pts)):
                key_pts.append(self.track.key_pts[key_pt_idx_s + i])

        for stageidx in range(self.N):
            # Default to respecting obstacles
            obs_deactivate = False
            # deactivate prediction obstacle avoidance if in blocking-mode
            if (blocking) and (stageidx > 0 or obstacle[0] is None):
                obs_deactivate = True
            if obstacle[stageidx].h == 0:
                obs_deactivate = True

            stage_p = []
            stage_p.append(obstacle[stageidx].std_local_x)
            stage_p.append(obstacle[stageidx].std_local_y)
            stage_p.append(x_ref[stageidx])  # x_ref (for blocking maneuvers)
            stage_p.append(xref_scale)  # x_ref (for blocking maneuvers)
            stage_p.append(s0 if stageidx == self.N - 1 else -100)
            stage_p.append(stageidx)
            stage_p.append(obstacle[stageidx].x_tran if not blocking else -100)
            stage_p.append(obstacle[stageidx].s if not blocking else -100)
            # 2026-12-07 coursework용 수정: 첫 단계의 미사용 상대 위치에 무한대 대신 유한한 값 전달.
            stage_p.append((obstacle[stageidx - 1].s if stageidx > 0 else -100.0) if not blocking else -100)
            stage_p.extend(key_pts[0])
            stage_p.extend(key_pts[1])
            stage_p.extend(key_pts[2])
            stage_p.extend(key_pts[3])
            stage_p.extend(key_pts[4])
            stage_p.extend([self.track.track_length])
            stage_p.extend([self.Qc, self.Ql, self.Q_theta, self.Q_xref, self.R_d, self.R_delta, self.half_width])
            stage_p.extend([
                obstacle[stageidx].xc,
                obstacle[stageidx].yc,
                obstacle[stageidx].s,
                obstacle[stageidx].psi,
                obstacle[stageidx].h,
                obstacle[stageidx].w,
                obs_deactivate  # deactivate obstacle by default
            ])

            parameters.append(stage_p)

            # 2 slack constraints, 4 cost variables
            if self.slack:
                parameters.extend(np.array([self.Q_cs / ((1 + 2 * stageidx)), self.l_cs / ((1 + 2 * stageidx)),
                                            self.Q_ts, self.Q_vmax, self.Q_cs_e, self.l_cs_e,
                                            self.vlong_max_soft if speed_refs is None else speed_refs[stageidx]
                                            ]).reshape((7, -1)))
            # 2026-12-07 coursework용 수정: 곡률과 중심선 기준은 한 번의 최적화 동안 고정하고 매 제어 시점 갱신.
            # Freeze curvature along the warm start for this solve. The
            # piecewise track curvature otherwise makes RK4 discontinuous
            # when an optimized state crosses a straight/curve boundary.
            curvature_s = state.p.s if stageidx == 0 else self.x_ws[stageidx, 7]
            curvature = float(self.dynamics.get_curvature(curvature_s))
            parameters.append(np.array([curvature]))
            theta_ref = state.p.s if stageidx == 0 else self.x_ws[stageidx, 9]
            reference_x, reference_y, reference_psi = self.track.local_to_global((theta_ref, 0.0, 0.0))
            parameters.append(np.array([theta_ref, reference_x, reference_y, reference_psi]))

        parameters = np.concatenate(parameters)
        # 2026-12-07 coursework용 수정: 현재 상태에서 입력 계획을 재적분해 초기 추정 경로 구성.
        # acados uses one parameter vector per shooting stage.
        stage_parameters = parameters.reshape(self.N, len(self.pvars))
        initial_state = np.concatenate((x, [state.p.s, state.p.s], self.u_prev))

        state_guess = initial_state.copy()
        for k in range(self.N):
            input_guess = np.concatenate((self.u_ws[k], [0.0, 0.0]))
            self.solver.set(k, "p", stage_parameters[k])
            self.solver.set(k, "x", state_guess)
            self.solver.set(k, "u", input_guess)
            state_guess = np.asarray(self._stage_dynamics(state_guess, input_guess, stage_parameters[k])).reshape(-1)
        self.solver.set(self.N, "x", state_guess)

        self.solver.set(0, "lbx", initial_state)
        self.solver.set(0, "ubx", initial_state)
        # 2026-12-07 coursework용 수정: 20회 계산 후 필요할 때 80회 추가 계산, 원래 상태 코드와 잔차 보존.
        start_time = time.perf_counter()
        self.solver.options_set("max_iter", 20)
        status = self.solver.solve()
        residuals = self.solver.get_residuals()
        if status == 2 and (not np.isfinite(residuals).all() or np.max(residuals[1:]) > 1e-4):
            self.solver.options_set("max_iter", 80)
            status = self.solver.solve()
            residuals = self.solver.get_residuals()
        elapsed = time.perf_counter() - start_time
        feasible = np.isfinite(residuals).all() and np.max(residuals[1:]) <= 1e-4
        finite_solution = True
        for k in range(self.N + 1):
            finite_solution = finite_solution and np.isfinite(self.solver.get(k, "x")).all()
            if k < self.N:
                finite_solution = finite_solution and np.isfinite(self.solver.get(k, "u")).all()
        # Status 2 means the SQP iteration limit, not convergence. A feasible
        # approximate MPC solution can still drive the simulator. Keep its
        # raw status and residuals so dataset audits can distinguish it.
        # 2026-12-07 coursework용 수정: 완전 수렴과 제약을 만족한 반복 한도 해를 구분해 사용.
        usable = finite_solution and feasible and status in (0, 2)
        exitflag = 1 if usable else -1
        solve_info = SimpleNamespace(solvetime=elapsed, acados_status=status,
                                     residuals=residuals.tolist(), converged=status == 0)

        # 2026-12-07 coursework용 수정: acados의 단계별 출력을 기존 MPCC 예측·제어 반환 형식에 연결.
        output = {}
        if exitflag == 1:
            for k in range(self.N):
                solution_state = self.solver.get(k, "x")
                solution_input = self.solver.get(k, "u")
                output["x%02d" % (k + 1)] = np.concatenate(
                    (solution_state[:self.n], solution_input[:self.d])
                )

        if exitflag == 1:
            info = {"success": True, "return_status": "Converged" if status == 0 else "Feasible iteration limit",
                    "solve_time": solve_info.solvetime, "info": solve_info}

            for k in range(self.N):
                sol = output["x%02d" % (k + 1)]
                self.x_pred[k, :] = sol[:self.n]
                self.u_pred[k, :] = sol[self.n:self.n + self.d]

            # Construct initial guess for next iteration
            x_ws = self.x_pred[1:]
            u_ws = self.u_pred[1:]
            if self.all_tracks:
                q_integrated = np.array(self.dynamics.f_d_rk4_forces(x_ws[-1, :-2], self.track.track_length, ca.transpose(
                        ca.horzcat(key_pts[0], key_pts[1], key_pts[2], key_pts[3], key_pts[4])),
                                                                 u_ws[-1, :-1]))
                x_ws = np.vstack((x_ws,
                                  np.append(q_integrated,
                                            (q_integrated[7][0], x_ws[-1, -1]))))  # TODO fix this
            else:
                q_integrated = np.array(self.dynamics.f_d_rk4(x_ws[-1, :-2],
                                                          u_ws[-1, :-1]))
                x_ws = np.vstack((x_ws,
                                  np.append(q_integrated,
                                            (q_integrated[7][0], x_ws[-1, -1]))))  # TODO fix this
            u_ws = np.vstack((u_ws, u_ws[-1]))  # stack previous input
            self.set_warm_start(x_ws, u_ws)

            u = self.u_pred[0]
            self.n_sol_count = 0

            self.dynamics.qu2prediction(self.state_input_prediction, self.x_pred, self.u_pred)


        else:
            info = {"success": False, "return_status": 'Solving Failed, exitflag = %d' % exitflag, "solve_time": None,
                    "info": solve_info}
            self.n_sol_count += 1
            u = self.u_pred[self.n_sol_count] if self.n_sol_count < self.u_pred.shape[0] else np.zeros((self.d))

        self.u_prev = u

        control = VehicleActuation()
        self.dynamics.u2input(control, u)

        return control, info, exitflag

    def _build_solver(self):
        # 2026-12-07 coursework용 수정: 기존 비용·제약을 연결한 acados OCP 생성과 솔버 재사용.
        if not self.slack:
            raise NotImplementedError("acados MPCC currently requires slack=True")
        cache_key = (
            self.solver_name,
            repr(self.control_params),
            repr(self.dynamics.model_config),
            self.all_tracks,
        )
        if cache_key in self._solver_cache:
            self.solver, self._stage_dynamics = self._solver_cache[cache_key]
            return

        def nonlinear_ineq(z, p):
            # Extract states
            posx = z[self.zvars.index('posx')]
            posy = z[self.zvars.index('posy')]
            psi = z[self.zvars.index('psi')]

            if self.slack:
                obstacle_slack = z[self.zvars.index('obs_slack')]
                obstacle_slack_e = z[self.zvars.index('obs_slack_e')]

            # Ellipsoidal obstacle
            std_x = p[self.pvars.index('std_x')]
            std_y = p[self.pvars.index('std_y')]
            x_ob = p[self.pvars.index('x_ob')]
            y_ob = p[self.pvars.index('y_ob')]
            psi_ob = p[self.pvars.index('psi_ob')]
            l_ob = p[self.pvars.index('l_ob')]
            w_ob = p[self.pvars.index('w_ob')]
            deactivate_ob = p[self.pvars.index('deactivate_ob')]
            step = p[self.pvars.index('N')]

            s = ca.sin(psi_ob)
            c = ca.cos(psi_ob)

            # 4 Disks to approximate box car shape
            r_d = self.widthcar / 1.8
            dl = self.lencar * 0.9 / 3
            s_e = ca.sin(psi)
            c_e = ca.cos(psi)

            dx1 = x_ob - (posx - 3 * dl * c_e / 2)
            dx2 = x_ob - (posx - dl * c_e / 2)
            dx3 = x_ob - (posx + dl * c_e / 2)
            dx4 = x_ob - (posx + 3 * dl * c_e / 2)
            dy1 = y_ob - (posy - 3 * dl * s_e / 2)
            dy2 = y_ob - (posy - dl * s_e / 2)
            dy3 = y_ob - (posy + dl * s_e / 2)
            dy4 = y_ob - (posy + 3 * dl * s_e / 2)

            if self.slack:
                # this is the minimum allowed distance in TV heading direction.
                # It is scaled up by std_x, std_y (uncertainty along TV heading)
                # Within this scaling, violation of the minimum distance is allowed due to slack
                # hard constraint on collision!
                slack_l_hard = ca.if_else(step > -1, 0.2 * (self.lencar - self.lencar * obstacle_slack_e / 10), 0)
                slack_w_hard = ca.if_else(step > -1, 0.2 * (self.widthcar - self.widthcar * obstacle_slack_e / 10), 0)
                slack_l = ca.if_else(std_x == 0, slack_l_hard,
                                     + std_x * 1 - std_x * obstacle_slack + slack_l_hard)
                slack_w = ca.if_else(std_y == 0, slack_w_hard,
                                     + std_y * 1 - std_y * obstacle_slack + slack_w_hard)

                a = (l_ob / np.sqrt(2) + r_d + slack_l)
                b = (w_ob / np.sqrt(2) + r_d + slack_w)

            # deactivate_ob = ca.if_else(ca.logic_and(s_prev > s_obs_prev + 0.02, step>1), 1, deactivate_ob)
            i1 = (c * dx1 - s * dy1) ** 2 * 1 / (a ** 2 + 0.0001) + (s * dx1 + c * dy1) ** 2 * 1 / (b ** 2 + 0.001)
            i2 = (c * dx2 - s * dy2) ** 2 * 1 / (a ** 2 + 0.0001) + (s * dx2 + c * dy2) ** 2 * 1 / (b ** 2 + 0.001)
            i3 = (c * dx3 - s * dy3) ** 2 * 1 / (a ** 2 + 0.0001) + (s * dx3 + c * dy3) ** 2 * 1 / (b ** 2 + 0.001)
            i4 = (c * dx4 - s * dy4) ** 2 * 1 / (a ** 2 + 0.0001) + (s * dx4 + c * dy4) ** 2 * 1 / (b ** 2 + 0.001)

            obsval1 = ca.if_else(deactivate_ob == 1, 2, i1)
            obsval2 = ca.if_else(deactivate_ob == 1, 2, i2)
            obsval3 = ca.if_else(deactivate_ob == 1, 2, i3)
            obsval4 = ca.if_else(deactivate_ob == 1, 2, i4)

            # Concatenate
            hval = ca.vertcat(-1, 1, obsval1, obsval2, obsval3, obsval4)
            return hval

        def objective_cost(z, p):
            # Track params (Key points, length and width)
            kp1 = p[self.pvars.index('kp1_0'):self.pvars.index('kp1_0') + 6]
            kp2 = p[self.pvars.index('kp2_0'):self.pvars.index('kp2_0') + 6]
            kp3 = p[self.pvars.index('kp3_0'):self.pvars.index('kp3_0') + 6]
            kp4 = p[self.pvars.index('kp4_0'):self.pvars.index('kp4_0') + 6]
            kp5 = p[self.pvars.index('kp5_0'):self.pvars.index('kp5_0') + 6]
            t_l = p[self.pvars.index('track_length')]
            r = p[self.pvars.index('r')]

            # Cost and behavior params
            Qc = p[self.pvars.index('Qc')]
            Ql = p[self.pvars.index('Ql')]
            Q_theta = p[self.pvars.index('Q_theta')]
            R_d = p[self.pvars.index('R_d')]
            R_delta = p[self.pvars.index('R_delta')]
            Q_xref = p[self.pvars.index('Q_xref')]
            vlong_max_soft = p[self.pvars.index('vlong_max_soft')]

            # Blocking reference
            xref = p[self.pvars.index('xref')]
            xref_scale = p[self.pvars.index('xref_scale')]

            # States
            v_long = z[self.zvars.index('vx')]
            posx = z[self.zvars.index('posx')]
            posy = z[self.zvars.index('posy')]
            x_tran = z[self.zvars.index('x_tran')]  # todo: replace
            deactivate_ob = p[self.pvars.index('deactivate_ob')]

            # progress states
            theta = z[self.zvars.index('theta')]
            v_proj_prev = z[self.zvars.index('v_proj_prev')]

            # Obstacle avoidance params
            std_x = p[self.pvars.index('std_x')]
            std_y = p[self.pvars.index('std_y')]
            Q_xref /= ca.power((1 + xref_scale), 2)

            if self.slack:
                obstacle_slack = z[self.zvars.index('obs_slack')]
                Q_cs = p[self.pvars.index('Q_cs')]
                l_cs = p[self.pvars.index('l_cs')]

                Q_ts = p[self.pvars.index('Q_ts')]
                Q_vmax = p[self.pvars.index('Q_vmax')]

                obstacle_slack_e = z[self.zvars.index('obs_slack_e')]
                Q_cs_e = p[self.pvars.index('Q_cs_e')]
                l_cs_e = p[self.pvars.index('l_cs_e')]

            # Extract inputs
            u_a = z[self.zvars.index('u_a')]
            u_delta = z[self.zvars.index('u_delta')]
            u_a_prev = z[self.zvars.index('u_a_prev')]
            u_delta_prev = z[self.zvars.index('u_delta_prev')]
            u_a_dot = u_a - u_a_prev
            u_delta_dot = u_delta - u_delta_prev

            # Approximate linearized contouring and lag error
            # 2026-12-07 coursework용 수정: 직선·곡선 경계의 최적화 불안정을 줄이도록 중심선을 선형 근사.
            # Linearize the centerline at each warm-start progress value.
            # This is the local contour/lag approximation used by MPCC.
            psit = p[self.pvars.index("reference_psi")]
            delta_s = theta - p[self.pvars.index("reference_s")]
            xt_hat = p[self.pvars.index("reference_x")] + ca.cos(psit) * delta_s
            yt_hat = p[self.pvars.index("reference_y")] + ca.sin(psit) * delta_s
            sin_psit = ca.sin(psit)
            cos_psit = ca.cos(psit)
            e_cont = -sin_psit * (xt_hat - posx) + cos_psit * (yt_hat - posy)
            e_lag = cos_psit * (xt_hat - posx) + sin_psit * (yt_hat - posy)

            # if self.solver_name == 'mpcc_h2h_tv_lab_track':
            #     e_cont -= 0.2

            # Contouring + Lag + Input - Progress + delta input
            cost = ca.bilin(Qc, e_cont, e_cont) + ca.bilin(Ql, e_lag, e_lag) + \
                   ca.bilin(R_d, u_a, u_a) + ca.bilin(R_delta, u_delta, u_delta) - Q_theta * v_proj_prev * self.dt + \
                   ca.bilin(R_d, u_a_dot, u_a_dot) + ca.bilin(R_delta, u_delta_dot, u_delta_dot)

            # Reference tracking cost todo: replace xtran by e_cont and test 
            cost += ca.if_else(xref == -20, 0, ca.bilin(Q_xref, -e_cont - xref, -e_cont - xref))

            if self.slack:
                # Obstacle Slack, scale by size
                avg_std = (std_x + std_y) / 2
                cost += ca.if_else(ca.logic_or(deactivate_ob, avg_std == 0), 0,
                                   (ca.power(obstacle_slack, 2) * Q_cs + obstacle_slack * l_cs) / avg_std)
                # Inner Safety bound, extreme slack
                cost += ca.if_else(deactivate_ob, 0, ca.power(obstacle_slack_e, 2) * Q_cs_e + obstacle_slack_e * l_cs_e)
                # Reference Speeds todo: only punish > v_max, not < v_max!
                cost += ca.fmax(v_long - vlong_max_soft, 0) ** 2 * Q_vmax
                # Track boundary constraints
                cost += ca.fmax(ca.fabs(e_cont) - (r - self.widthcar), 0) ** 2 * Q_ts
            return cost

        def stage_input_rate_constraint(z, p):
            # Extract inputs
            u_a = z[self.zvars.index('u_a')]
            u_delta = z[self.zvars.index('u_delta')]
            v_proj = z[self.zvars.index('v_proj')]

            u_a_prev = z[self.zvars.index('u_a_prev')]
            u_delta_prev = z[self.zvars.index('u_delta_prev')]
            v_proj_prev = z[self.zvars.index('v_proj_prev')]

            u_a_dot = u_a - u_a_prev
            u_delta_dot = u_delta - u_delta_prev
            v_proj_dot = v_proj - v_proj_prev

            return ca.vertcat(u_a_dot, u_delta_dot, v_proj_dot)

        # 2026-12-07 coursework용 수정: 제어기 내부 RK4에는 단계별 고정 곡률 사용. 시뮬레이터 모델은 별도 유지.
        dynamics = self.dynamics
        kappa = ca.SX.sym("stage_kappa")
        ds = (dynamics.sym_vx * ca.cos(dynamics.sym_epsi) - dynamics.sym_vy * ca.sin(dynamics.sym_epsi)) / (1 - dynamics.sym_xtran * kappa)
        dq = ca.vertcat(dynamics.sym_dq_f[:6], dynamics.sym_psidot - kappa * ds,
                        ds, dynamics.sym_dxtran)
        smooth_dynamics = ca.Function("mpcc_fixed_curvature", [dynamics.sym_q, dynamics.sym_u, kappa], [dq])

        def stage_equality_constraint(z, p):
            q = z[:self.n - 2]
            # Get u states, shifted by two due to extra approximation states
            u = z[self.n:self.n + self.d]
            kp1 = p[self.pvars.index('kp1_0'):self.pvars.index('kp1_0') + 6]
            kp2 = p[self.pvars.index('kp2_0'):self.pvars.index('kp2_0') + 6]
            kp3 = p[self.pvars.index('kp3_0'):self.pvars.index('kp3_0') + 6]
            kp4 = p[self.pvars.index('kp4_0'):self.pvars.index('kp4_0') + 6]
            kp5 = p[self.pvars.index('kp5_0'):self.pvars.index('kp5_0') + 6]
            t_l = p[self.pvars.index('track_length')]
            integrated = q
            curvature = p[self.pvars.index("stage_curvature")]
            for _ in range(dynamics.M):
                h = dynamics.h
                a1 = smooth_dynamics(integrated, u[:-1], curvature)
                a2 = smooth_dynamics(integrated + h * a1 / 2, u[:-1], curvature)
                a3 = smooth_dynamics(integrated + h * a2 / 2, u[:-1], curvature)
                a4 = smooth_dynamics(integrated + h * a3, u[:-1], curvature)
                integrated = integrated + h * (a1 + 2 * a2 + 2 * a3 + a4) / 6
            # theta next is theta prev + vk/Ts
            return ca.vertcat(integrated, z[self.zvars.index('theta')] + z[self.zvars.index('v_proj')] * self.dt,
                              q[self.zvars.index('s')], u)

        # Original FORCES stage: z = [vehicle state (11), input (3),
        # previous input (3), obstacle slack (2)].
        # In acados the previous input becomes part of the state and the
        # explicit slacks become two extra controls.
        # 2026-12-07 coursework용 수정: 이전 입력을 상태에, 기존 명시적 slack을 추가 입력에 배치.
        model = AcadosModel()
        signature = pathlib.Path(__file__).read_bytes() + repr(cache_key).encode()
        model.name = self.solver_name + "_" + hashlib.sha256(signature).hexdigest()[:12]
        model.x = ca.SX.sym("x", self.n + self.d)
        model.u = ca.SX.sym("u", self.d + 2)
        model.p = ca.SX.sym("p", len(self.pvars))
        z = ca.vertcat(
            model.x[:self.n],
            model.u[:self.d],
            model.x[self.n:],
            model.u[self.d:],
        )

        model.disc_dyn_expr = stage_equality_constraint(z, model.p)
        self._stage_dynamics = ca.Function("mpcc_stage_step", [model.x, model.u, model.p], [model.disc_dyn_expr])
        model.cost_expr_ext_cost = objective_cost(z, model.p)
        model.cost_expr_ext_cost_e = 0 * model.x[0]
        nonlinear = ca.vertcat(
            nonlinear_ineq(z, model.p),
            stage_input_rate_constraint(z, model.p),
        )
        model.con_h_expr = nonlinear
        model.con_h_expr_0 = nonlinear

        # 2026-12-07 coursework용 수정: SQP·HPIPM, Hessian 보정, 허용 오차 등 acados 계산 설정.
        ocp = AcadosOcp()
        ocp.model = model
        ocp.solver_options.N_horizon = self.N
        ocp.solver_options.tf = self.N * self.dt
        ocp.solver_options.integrator_type = "DISCRETE"
        ocp.solver_options.qp_solver = "PARTIAL_CONDENSING_HPIPM"
        ocp.solver_options.nlp_solver_type = "SQP"
        ocp.solver_options.hessian_approx = "EXACT"
        ocp.solver_options.levenberg_marquardt = 10.0
        # Constraint curvature can make the QP indefinite. Keep the cost
        # Hessian, project its negative eigenvalues, and linearize constraints.
        ocp.solver_options.exact_hess_dyn = 0
        ocp.solver_options.exact_hess_constr = 0
        ocp.solver_options.regularize_method = "PROJECT"
        ocp.solver_options.qp_solver_ric_alg = 0
        ocp.solver_options.qp_solver_cond_ric_alg = 0
        ocp.solver_options.qp_solver_iter_max = 100
        ocp.solver_options.nlp_solver_tol_stat = 1e-4
        ocp.solver_options.nlp_solver_tol_eq = 1e-4
        ocp.solver_options.nlp_solver_tol_ineq = 1e-4
        ocp.solver_options.nlp_solver_tol_comp = 1e-4
        ocp.solver_options.nlp_qp_tol_strategy = "FIXED_QP_TOL"
        ocp.solver_options.qp_solver_tol_stat = 1e-6
        ocp.solver_options.qp_solver_tol_eq = 1e-6
        ocp.solver_options.qp_solver_tol_ineq = 1e-6
        ocp.solver_options.qp_solver_tol_comp = 1e-6
        ocp.solver_options.globalization = "MERIT_BACKTRACKING"
        ocp.solver_options.globalization_line_search_use_sufficient_descent = 1
        ocp.solver_options.nlp_solver_max_iter = 80
        ocp.solver_options.print_level = 0
        ocp.cost.cost_type = "EXTERNAL"
        ocp.cost.cost_type_e = "EXTERNAL"
        ocp.parameter_values = np.zeros(len(self.pvars))

        # 2026-12-07 coursework용 수정: 상태·입력 범위와 비선형·입력 변화량 제약을 acados에 연결.
        # The FORCES model constrains all shooting stages. x0 is overwritten
        # with the measured vehicle state before each solve.
        state_lb = np.concatenate(
            (self.state_lb, [self.state_lb[self.zvars.index("s")]], self.input_lb)
        )
        state_ub = np.concatenate(
            (self.state_ub, [self.state_ub[self.zvars.index("s")]], self.input_ub)
        )
        finite_state = np.flatnonzero(np.isfinite(state_lb) | np.isfinite(state_ub))
        ocp.constraints.idxbx = finite_state
        ocp.constraints.lbx = np.maximum(state_lb[finite_state], -1e10)
        ocp.constraints.ubx = np.minimum(state_ub[finite_state], 1e10)
        ocp.constraints.x0 = np.zeros(self.n + self.d)

        input_lb = np.concatenate((self.input_lb, [0.0, 0.0]))
        input_ub = np.concatenate((self.input_ub, [1.0, 15.0]))
        ocp.constraints.idxbu = np.arange(self.d + 2)
        ocp.constraints.lbu = input_lb
        ocp.constraints.ubu = input_ub

        constraint_lb = np.concatenate(
            ([-1e10, 0.0, 1.0, 1.0, 1.0, 1.0], self.input_rate_lb * self.dt)
        )
        constraint_ub = np.concatenate(
            ([0.0, 1e10, 1e10, 1e10, 1e10, 1e10], self.input_rate_ub * self.dt)
        )
        constraint_lb = np.maximum(constraint_lb, -1e10)
        constraint_ub = np.minimum(constraint_ub, 1e10)
        ocp.constraints.lh = constraint_lb
        ocp.constraints.uh = constraint_ub
        ocp.constraints.lh_0 = constraint_lb
        ocp.constraints.uh_0 = constraint_ub

        # 2026-12-07 coursework용 수정: 빌드된 acados 경로 확인, 솔버 코드 생성·캐시 경로 설정.
        acados_root = os.environ.get("ACADOS_SOURCE_DIR")
        if not acados_root:
            raise RuntimeError(
                "Set ACADOS_SOURCE_DIR to the built acados source directory"
            )
        acados_root = pathlib.Path(acados_root).resolve()
        library_dir = acados_root / "lib"
        if not library_dir.exists():
            raise RuntimeError("acados libraries are missing: " + str(library_dir))
        ocp.acados_lib_path = str(library_dir).replace(os.sep, "/")
        export_dir = pathlib.Path(tempfile.gettempdir()) / "barcgp_acados" / model.name
        export_dir.mkdir(parents=True, exist_ok=True)
        ocp.code_gen_options.code_export_directory = str(export_dir).replace(os.sep, "/")
        reuse = (export_dir / (model.name + ".json")).exists()

        # 2026-12-07 coursework용 수정: Windows에서는 Visual Studio CMake 빌드를 한 작업씩 실행.
        if os.name == "nt":
            builder = ocp_get_default_cmake_builder()
            builder.generator = os.environ.get("CMAKE_GENERATOR", "Visual Studio 18 2026")
            builder.additional_cmake_options = ""
            # A single compiler job avoids MSBuild failures on this laptop.
            def build_serially():
                return 'cmake --build "' + builder._build_dir + '" --config Release --parallel 1'
            builder.get_cmd2_build = build_serially
            self.solver = AcadosOcpSolver(
                ocp, json_file=str(export_dir / (model.name + ".json")),
                cmake_builder=builder,
                generate=not reuse, build=not reuse,
            )
        else:
            self.solver = AcadosOcpSolver(
                ocp, json_file=str(export_dir / (model.name + ".json")),
                generate=not reuse, build=not reuse,
            )
        self._solver_cache[cache_key] = (self.solver, self._stage_dynamics)

    def aggressive_blocking_policy(self, ego_state: VehicleState, tv_state: VehicleState,
                                   tv_prediction: VehiclePrediction = None):
        """
        Aggressive Blocking Policy. Will try to match x_tran of tv_state at all costs.
        """
        if tv_state is not None and tv_state.p.s < ego_state.p.s:
            blocking = True
            xt = tv_state.p.x_tran
            x_ref = np.sign(xt) * min(self.track.half_width, abs(float(xt)))
        else:
            # non-blocking mode
            x_ref = -20
            blocking = False
        return x_ref, blocking

    def only_right_blocking_policy(self, ego_state: VehicleState, tv_state: VehicleState,
                                   tv_prediction: VehiclePrediction = None):
        """
        Aggressive Blocking Policy. Will try to match x_tran of tv_state at all costs if TV is on the right
        """
        if tv_state is not None and tv_state.p.s < ego_state.p.s:
            blocking = True
            if tv_state.p.x_tran < ego_state.p.x_tran:
                xt = tv_state.p.x_tran
                x_ref = np.sign(xt) * min(self.track.half_width, abs(float(xt)))
            else:
                x_ref = -20
        else:
            # non-blocking mode
            x_ref = -20
            blocking = False
        return x_ref, blocking

    def only_left_blocking_policy(self, ego_state: VehicleState, tv_state: VehicleState,
                                  tv_prediction: VehiclePrediction = None):
        """
        Aggressive Blocking Policy. Will try to match x_tran of tv_state at all costs if TV is on the right
        """
        if tv_state is not None and tv_state.p.s < ego_state.p.s:
            blocking = True
            if tv_state.p.x_tran > ego_state.p.x_tran:
                xt = tv_state.p.x_tran
                x_ref = np.sign(xt) * min(self.track.half_width, abs(float(xt)))
            else:
                x_ref = -20
        else:
            # non-blocking mode
            x_ref = -20
            blocking = False
        return x_ref, blocking

    def no_blocking_policy(self, ego_state: VehicleState, tv_state: VehicleState,
                           tv_prediction: VehiclePrediction = None):
        """
        Aggressive Blocking Policy. Will try to match x_tran of tv_state at all costs if TV is on the right
        """
        if tv_state is not None and ego_state.p.s > tv_state.p.s+0.1:
            return -20, True
        return -20, False

    def get_reference_d_ca(self, s, s_ob, x_tran_ob, track_width, left=False):
        dmax = (left * track_width - left * x_tran_ob) / 2
        length = 1 * self.lencar
        dslope1 = dmax / (length) * (s - (s_ob - length))
        dslope2 = -dmax / (length) * (s - (s_ob + length)) + dmax
        return ca.if_else(ca.logic_or(s < s_ob - length, s > s_ob + length), 0,
                          ca.if_else(ca.logic_and(s > s_ob - length, s < s_ob + length), dmax,
                                     ca.if_else(s < s_ob, dslope1, dslope2)))

    def get_corridor(self, s, s_ob, x_tran_ob, track_width, left=True):
        length = 1 * self.lencar
        track_min = - track_width
        track_max = track_width
        dslope1 = ca.if_else(left, (x_tran_ob - track_min) / (length) * (s - (s_ob - length)) + track_min,
                             (x_tran_ob - track_max) / (length) * (s - (s_ob - length)) + track_max)
        dslope2 = ca.if_else(left, (track_min - x_tran_ob) / (length) * (s - (s_ob + length)) + x_tran_ob,
                             (track_max - x_tran_ob) / (length) * (s - (s_ob + length)) + x_tran_ob)
        tran_min = ca.if_else(ca.logic_or(s < s_ob - length, s > s_ob + length), track_min, ca.if_else(left, ca.if_else(
            ca.logic_and(s > s_ob - length, s < s_ob + length), x_tran_ob, ca.if_else(s < s_ob, dslope1, dslope2)),
                                                                                                       track_min))
        tran_max = ca.if_else(ca.logic_or(s < s_ob - length, s > s_ob + length), track_max, ca.if_else(left, track_max,
                                                                                                       ca.if_else(
                                                                                                           ca.logic_and(
                                                                                                               s > s_ob - length,
                                                                                                               s < s_ob + length),
                                                                                                           x_tran_ob,
                                                                                                           ca.if_else(
                                                                                                               s < s_ob,
                                                                                                               dslope1,
                                                                                                               dslope2))))

        return tran_min, tran_max
