"""
Create MDN inputs and training samples from saved SimData rollouts.
Feature order here must also be used when preparing inputs for live prediction.

* SimData에서 mdn prediction용으로 정제된 데이터 뽑는 파일 *
- SimData Rollout = 주행 기록 (ev-ov) 에서 MDN Input 뽑기 = 필요한 것만 정제 하기
- 필요한 Feature 순서 맞춰서 뽑는 파일임. 순서 필요한 이유
- Candidate Conditioned라 순서 반드시 매칭 되어 mdn에 input으로 넣어야 함.

"""

import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset



#* <학습용+검증용> 한 시점의 특징 순서. 학습 데이터와 실시간 HistoryBuffer가 함께 사용한다.
# 한 시점의 상태를 특징 9개로 변환하기 위한 함수인데, Representation의 Input으로 변형하기 위한 함수이다. 
# 지금 Representation의 history buffer가 변환하는 기능이 없어서 여기에다가 작성
def history_feature_row(ego, opponent, track, previous_accel, curvature=None, z_dim=9):
    relative_s = opponent.p.s - ego.p.s
    # previous_accel 은 저장된 제어 명령

    # track에 circuit 설정이 없으면 기존처럼 순환 트랙으로 취급한다.
    is_circuit = getattr(track, "circuit", True)
    if is_circuit:
        length = track.track_length
        relative_s = (relative_s + length / 2) % length - length / 2

    if curvature is None:
        curvature = opponent.lookahead.curvature
    curvature = list(curvature[:3])

    if len(curvature) != 3:
        raise ValueError("curvature must contain three values")

    row = [
        relative_s,
        opponent.p.x_tran,
        ego.p.x_tran,
        opponent.v.v_long,
        ego.v.v_long,
        float(previous_accel),
    ]
    row.extend(curvature)


    # 한 시점의 값은 상대와 ego의 앞뒤 거리, 상대 횡위치, ego 행위치
    # 상대와 ego의 앞뒤 거리, 상대 횡위치, ego 횡위치
    # 상대 속도, ego 속도, ego 가속 제어 명령 u_a, 상대 위치에서 본 전방 곡률 3개

    if z_dim == 11:
        row += [opponent.p.e_psi, ego.p.e_psi]
    elif z_dim != 9:
        raise ValueError("z_dim must be 9 or 11")
    return row


#* <학습용> 저장된 Sim-Data에서 Representation 입력 [M, 9] 만들기
# SimData는 이미 끝난 주행 기록 이므로 그거를
# 과거 M개 상태로 잘라서 Representation 입력으로 만들어야함 !!
# 즉, 과거 M개 상태로 잘라서 만드는 것
def build_history_features(ego_history, target_history, track):
    if len(ego_history) != len(target_history):
        raise ValueError("ego and opponent histories must have the same length")
    rows = []
    for ego, opponent in zip(ego_history, target_history):
        # 저장된 상태의 u_a는 그 상태에 도달할 때 적용한 제어다.
        accel = ego.u.u_a
        rows.append(history_feature_row(ego, opponent, track, accel))
    return np.asarray(rows, dtype=np.float32)



#* <학습용> 궤적을 (s, x_tran) 좌표 배열로 정리
def encode_candidate(ego_prediction):
    if hasattr(ego_prediction, "s") and hasattr(ego_prediction, "x_tran"):
        coordinates = np.column_stack((ego_prediction.s, ego_prediction.x_tran))
        return coordinates.astype(np.float32)

    coordinates = []
    for state in ego_prediction:
        coordinates.append((state.p.s, state.p.x_tran))
    return np.asarray(coordinates, dtype=np.float32).reshape(-1, 2)



#* <학습용> SimData에서 입력, 정답 미래 궤적, 유효 시점 mask를 구성
# 저장된 주행 기록에서 모델을 학습시킬 한 문제씩 만드는 클래스 (한 세트 형성)
# 한 시점 t를 고르면 입력-정답-유효시점 mask

# <저장된 한 주행>
# → 1. 후보를 선택했던 "시점 t" 찾기
# → 2. 그 시점의 과거·현재·ego 후보를 "입력"으로 꺼내기 (입력)
# → 3. t 이후 실제 상대 궤적을 "정답"으로 꺼내기 (출력)
class MDNTrajectoryDataset(Dataset):
    def __init__(self, paths, history_len: int, horizon: int):
        if history_len < 1:
            raise ValueError("history_len and horizon must be positive")
        if horizon < 1:
            raise ValueError("history_len and horizon must be positive")
        self.history_len = history_len
        self.horizon = horizon
        self.episodes = []
        self.indices = []
        for path in paths:
            with Path(path).open("rb") as file:
                rollout = pickle.load(file)
            has_saved_candidates = hasattr(rollout, "ego_candidate_sets")
            if has_saved_candidates is False:
                raise ValueError(f"{path} has no Generation candidates; regenerate MDN rollouts")
            count = rollout.N
            count = min(count, len(rollout.ego_states))
            count = min(count, len(rollout.tar_states))
            count = min(count, len(rollout.ego_candidate_sets))
            if count <= history_len:
                continue
            episode_idx = len(self.episodes)
            self.episodes.append(rollout)
            for t in range(history_len - 1, count - 1):
                # None은 이 시점에 새 후보를 선택하지 않았다는 뜻이다.
                saved_candidates = rollout.ego_candidate_sets[t]
                if saved_candidates is None:
                    continue
                self.indices.append((episode_idx, t))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        episode_idx, t = self.indices[index]
        rollout = self.episodes[episode_idx]
        ego_states = rollout.ego_states
        opponent_states = rollout.tar_states
        start = t - self.history_len + 1
        history = build_history_features(
            ego_states[start:t + 1], opponent_states[start:t + 1],
            rollout.scenario_def.track,
        )

        # 시점 t에 만들고 실제 선택한 Generation 후보를 조건으로 사용한다. (prediction의 조건이 됨)
        candidates = np.asarray(rollout.ego_candidate_sets[t], dtype=np.float32)
        executed_idx = rollout.executed_candidate_indices[t]
        candidate_mask = rollout.ego_candidate_masks[t]
        if candidates.ndim != 3:
            raise ValueError("saved candidates must have shape [C, horizon, 2]")
        if candidates.shape[1] != self.horizon:
            raise ValueError("saved candidates must have shape [C, horizon, 2]")
        if candidates.shape[2] != 2:
            raise ValueError("saved candidates must have shape [C, horizon, 2]")
        if executed_idx is None:
            raise ValueError("executed candidate index must point to a valid candidate")
        selected_candidate_is_valid = bool(candidate_mask[executed_idx])
        if selected_candidate_is_valid is False:
            raise ValueError("executed candidate index must point to a valid candidate")

        available = min(self.horizon, len(opponent_states) - t - 1)
        opponent_future = np.zeros((self.horizon, 2), dtype=np.float32)
        future_states = opponent_states[t + 1:t + 1 + available]
        opponent_future[:available] = encode_candidate(future_states)
        valid_mask = np.zeros(self.horizon, dtype=bool)
        valid_mask[:available] = True

        return {
            "history": torch.from_numpy(history),
            "ego_candidates": torch.from_numpy(candidates),
            "opponent_current": torch.tensor(
                [opponent_states[t].p.s, opponent_states[t].p.x_tran], dtype=torch.float32
            ),
            "opponent_future": torch.from_numpy(opponent_future),
            "executed_candidate_idx": torch.tensor(executed_idx, dtype=torch.long),
            "valid_mask": torch.from_numpy(valid_mask),
        }
