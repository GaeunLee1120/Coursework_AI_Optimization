"""
Ego-only, fixed-index five-trajectory lattice, aligned at t+dt,...,t+H*dt.

"""
import numpy as np
from barcgp.mdn_config import GenConfig, VehicleConfig
from source_codes.utils.quintic import solve_quintic, evaluate_quintic


class Generation:

    #! 0. 초기화 함수
    def __init__(self, cfg: GenConfig, target_speed=None, veh=None):
        self.cfg = cfg  # 횡목표, 시간 간격, 예측 길이 등의 설정
        if target_speed is None:
            self.target_speed = cfg.target_speed
        else:
            self.target_speed = target_speed
        if veh:
            self.veh = veh
        else:
            self.veh = VehicleConfig()


    #! 1. 횡방향 목표 위치 d 하나에 대한 ego 미래 궤적을 만듦 (궤적 중 s, x_tran 만드는 함수)
    # 현재 위치·속도에서 시작해 목표 속도와 d에 부드럽게 도달하도록 s와 x_tran을 계산합니다.
    # 결과는 다음 시점부터 H개 시점까지의 (s, x_tran) 배열 [H, 2]입니다.
    def _build(self, ego_state, d):
        dt = self.cfg.dt
        horizon = self.cfg.horizon
        duration = horizon * dt

        current_speed = max(0.0, ego_state.v.v_long)
        target_speed = np.clip(self.target_speed, 0.2, self.veh.v_max)
        # 현재 속도에서 목표 속도로 변한다고 보고 도착 지점을 정한다.
        distance = (current_speed + target_speed) * duration / 2
        s_curve = solve_quintic(
            (ego_state.p.s, current_speed, 0.0),
            (ego_state.p.s + distance, target_speed, 0.0),
            duration,
        )

        lateral_speed = current_speed * np.sin(ego_state.p.e_psi) + ego_state.v.v_tran
        x_tran_curve = solve_quintic(
            (ego_state.p.x_tran, lateral_speed, 0.0),
            (d, 0.0, 0.0),
            duration,
        )

        trajectory = []
        for step in range(1, horizon + 1):
            future_time = step * dt
            future_s = evaluate_quintic(s_curve, future_time)
            future_x_tran = evaluate_quintic(x_tran_curve, future_time)
            trajectory.append([future_s, future_x_tran])
        return np.array(trajectory, dtype=np.float32)

    #! 2. 설정된 횡방향 목표마다 _build를 호출해 후보 전체를 만듭니다. (전체 trajectory 완성 함수)
    # _feasible로 각 후보를 검사하고, 후보 배열·유효 여부 mask·비상 상황 여부를 돌려줍니다.
    # 모두 탈락하면 감속하는 비상 후보를 넣고, 선택할 수 있도록 그 mask를 True로 둡니다.
    # 이때 emergency=True이며, mask=True가 원래 제한을 통과했다는 뜻은 아닙니다.
    # opp_state는 기존 호출 형식과 맞추기 위한 인자이며 후보 생성에는 쓰지 않습니다.
    def generate_all(self, ego_state, opp_state=None, track=None):
        if track is None:
            raise ValueError("A track map is required")

        candidate_list = []
        for lateral_target in self.cfg.lateral_offsets:
            candidate_list.append(self._build(ego_state, lateral_target))
        candidates = np.stack(candidate_list)

        valid_list = []
        for candidate in candidates:
            valid_list.append(self._feasible(candidate, ego_state, track))
        mask = np.array(valid_list)

        if mask.any():
            emergency = False
        else:
            emergency = True
        if emergency:
            # 모두 탈락하면 가운데 후보를 감속 경로로 바꾼다.
            # 이 mask=True는 원래 검사를 통과했다는 뜻이 아니다.
            middle_index = len(mask) // 2
            current_speed = max(ego_state.v.v_long, 0.0)
            stop_time = current_speed / abs(self.veh.min_accel)
            stop_time = min(stop_time, self.cfg.horizon * self.cfg.dt)

            for step in range(self.cfg.horizon):
                future_time = (step + 1) * self.cfg.dt
                elapsed = min(future_time, stop_time)
                future_s = ego_state.p.s + current_speed * elapsed
                future_s += 0.5 * self.veh.min_accel * elapsed**2
                candidates[middle_index, step, 0] = future_s
                candidates[middle_index, step, 1] = ego_state.p.x_tran
            mask[middle_index] = True

        return {"candidates": candidates, "mask": mask, "emergency": emergency}

    #! generate_all의 결과에서 mask가 True인 후보만 골라 목록으로 돌려줌 (필요한 것만 고르는 함수)
    # 전체 후보의 순서·원래 index·mask가 필요하면 generate_all을 사용합니다.
    def generate(self, ego_state, opp_state=None, track=None):
        result = self.generate_all(ego_state, opp_state, track)
        valid_candidates = []
        for index, candidate in enumerate(result["candidates"]):
            if result["mask"][index]:
                valid_candidates.append(candidate)
        return valid_candidates

    # 후보 궤적 tau가 차량과 트랙의 제한을 지키는지 검사합니다. (True/False 판독기)
    # 트랙 경계, 속도·가속도, 회전 반경·횡가속도를 확인해 True/False를 돌려줍니다.
    # state는 후보의 첫 점 직전인 현재 ego 상태입니다.
    def _feasible(self, tau, state, track):
        dt = self.cfg.dt
        vehicle = self.veh

        # 1. 모든 미래 점이 차량 폭을 고려한 트랙 안에 있는가?
        lateral_limit = track.track_width / 2 - vehicle.width / 2 - 0.03
        for point in tau:
            if abs(point[1]) > lateral_limit:
                return False

        # 현재 점도 넣어야 현재부터 첫 미래 점까지의 속도를 계산할 수 있다.
        points = [[state.p.s, state.p.x_tran]]
        for point in tau:
            points.append(point)

        # 2. 이웃한 점 사이의 속도와 가속도가 제한 안에 있는가?
        speeds = []
        previous_speed = state.v.v_long
        for index in range(1, len(points)):
            previous_s = points[index - 1][0]
            next_s = points[index][0]
            speed = (next_s - previous_s) / dt
            acceleration = (speed - previous_speed) / dt
            speeds.append(speed)
            previous_speed = speed

            if speed < -0.01 or speed > vehicle.v_max + 0.01:
                return False
            if acceleration > vehicle.max_accel + 0.2:
                return False
            if acceleration < vehicle.min_accel - 0.2:
                return False

        # 3. 트랙 좌표 (s, x_tran)를 실제 지도 좌표 (x, y)로 바꾼다.
        xy_points = []
        for s, x_tran in points:
            global_point = track.local_to_global((s, x_tran, 0))
            xy_points.append((global_point[0], global_point[1]))

        distances = []
        headings = []
        for index in range(1, len(xy_points)):
            dx = xy_points[index][0] - xy_points[index - 1][0]
            dy = xy_points[index][1] - xy_points[index - 1][1]
            distance = np.sqrt(dx**2 + dy**2)
            if distance < 1e-4:
                return False
            distances.append(distance)
            headings.append(np.arctan2(dy, dx))

        # -π와 π를 지날 때 방향각이 갑자기 튀지 않도록 이어 준다.
        headings = np.unwrap(headings)

        # 4. 너무 급하게 회전하거나 횡가속도가 큰 구간이 있는가?
        max_curvature = 1 / self.cfg.min_turn_radius
        for index in range(1, len(headings)):
            average_distance = (distances[index - 1] + distances[index]) / 2
            curvature = (headings[index] - headings[index - 1]) / max(average_distance, 1e-3)
            lateral_acceleration = speeds[index]**2 * abs(curvature)
            turn_is_valid = abs(curvature) <= max_curvature
            lateral_accel_is_valid = lateral_acceleration <= self.cfg.max_lateral_accel
            if turn_is_valid and lateral_accel_is_valid:
                continue
            return False
        return True
