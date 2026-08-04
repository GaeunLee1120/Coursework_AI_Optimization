import matplotlib.pyplot as plt
import matplotlib.patches as patches
from dataclasses import dataclass
from typing import Optional, List
import numpy as np


# ============================================================
# 레이어 1: 트랙 + 실제 위치 (항상 필요, 끄고 켤 일 없음)
# ============================================================
class TrackLayer:
    """ Frenet 뷰: x축 = s, y축 = e_lat. centerline은 (s, 0), 경계는 ±width/2 """
    def __init__(self, track):
        self.track = track

    def draw(self, ax):
        centerline = self.track.centerline
        width = self.track.width
        ax.plot(centerline[:,0], centerline[:,1], 'k--', linewidth=0.5)
        ax.plot(centerline[:,0], centerline[:,1]+width/2, 'k-', linewidth=1)
        ax.plot(centerline[:,0], centerline[:,1]-width/2, 'k-', linewidth=1)

    def draw_curvature(self, ax, s_lo, s_hi):
        """ 곡선 구간(κ≠0)을 옅은 색으로 칠해 트랙 어디쯤인지 보이게 한다 """
        s = np.arange(s_lo, s_hi, 0.5)
        kappa = np.array([self.track.get_curvature(si) for si in s])
        in_curve = kappa != 0
        ax.fill_between(s, -self.track.width/2, self.track.width/2,
                        where=in_curve, color='tab:blue', alpha=0.07, step='mid')


class VehicleLayer:
    def draw(self, ax, state, color, label):
        ax.add_patch(patches.Rectangle(
            (state.s-0.15, state.e_lat-0.1), 0.3, 0.2,
            color=color, label=label, zorder=5))


# ============================================================
# 레이어 2: 모듈별 오버레이 — 각자 독립, on/off 가능
# ============================================================
class GenerationLayer:
    """ [4] Generation의 ego 후보 궤적 J개 """
    def draw(self, ax, candidates: List[np.ndarray], selected_idx: Optional[int] = None):
        for i, τ in enumerate(candidates):
            if i == selected_idx:
                continue  # 선택된 건 DecisionLayer가 강조해서 그림
            ax.plot(τ[:,0], τ[:,1], color='lightgray', linewidth=0.8, alpha=0.6)


class PredictionLayer:
    """
    [5] Prediction의 opponent 반응 궤적 (multi-hypothesis)
      입력은 (K, T, 2) 배열 또는 (T,2) 리스트 둘 다 받는다.
      K개 갈래는 옅게, 그 평균은 진하게 그린다 — 갈래가 얼마나 벌어졌는지가 곧 불확실성이다.
    """
    def draw(self, ax, opp_predictions, mode_probs=None):
        arr = np.asarray(opp_predictions)
        if arr.ndim == 2:
            arr = arr[None, ...]
        for i, τ in enumerate(arr):
            alpha = mode_probs[i] if mode_probs is not None else 0.45
            ax.plot(τ[:, 0], τ[:, 1], color='orange', linewidth=1.1,
                    alpha=min(alpha, 1.0),
                    label='opp pred (K)' if i == 0 else None)
        if len(arr) > 1:
            m = arr.mean(axis=0)
            ax.plot(m[:, 0], m[:, 1], color='darkorange', linewidth=2.2,
                    zorder=3, label='pred mean')


class DecisionLayer:
    """ [5] Decision이 최종 선택한 ego 궤적 """
    def draw(self, ax, τ_selected: np.ndarray):
        ax.plot(τ_selected[:,0], τ_selected[:,1], color='green', linewidth=2.5, zorder=4, label='selected')


# ============================================================
# 조립부: Visualizer — 어떤 레이어를 켤지 여기서만 결정
# ============================================================
class Visualizer:
    def __init__(self, track, show_generation=True, show_prediction=False, show_decision=False):
        self.fig, self.ax = plt.subplots(figsize=(10,6))
        self.track_layer = TrackLayer(track)
        self.vehicle_layer = VehicleLayer()

        # 아직 없는 모듈은 플래그로 꺼둠 -> 나중에 True로만 바꾸면 됨
        self.show_generation = show_generation
        self.show_prediction = show_prediction
        self.show_decision = show_decision
        self.gen_layer = GenerationLayer()
        self.pred_layer = PredictionLayer()
        self.decision_layer = DecisionLayer()

    def draw_frame(self, ego_state, opp_state,
                   candidates=None, opp_predictions=None, mode_probs=None,
                   τ_selected=None, selected_idx=None, title=None):
        self.ax.clear()

        #* ego 기준 슬라이딩 윈도우 — s는 누적되므로 뷰를 따라 움직여야 한다
        s_lo, s_hi = ego_state.s - 8.0, ego_state.s + 25.0
        self.track_layer.draw_curvature(self.ax, s_lo, s_hi)
        self.track_layer.draw(self.ax)

        if self.show_generation and candidates is not None:
            self.gen_layer.draw(self.ax, candidates, selected_idx)

        if self.show_prediction and opp_predictions is not None:
            self.pred_layer.draw(self.ax, opp_predictions, mode_probs)

        if self.show_decision and τ_selected is not None:
            self.decision_layer.draw(self.ax, τ_selected)

        self.vehicle_layer.draw(self.ax, ego_state, 'blue', 'ego')
        self.vehicle_layer.draw(self.ax, opp_state, 'red', 'opp')

        self.ax.set_xlim(s_lo, s_hi)
        self.ax.set_ylim(-self.track_layer.track.width/2 - 0.5,
                          self.track_layer.track.width/2 + 0.5)
        self.ax.set_xlabel('s [m]')
        self.ax.set_ylabel('e_lat [m]')
        if title:
            self.ax.set_title(title, fontsize=10)
        self.ax.legend(loc='upper right', fontsize=8)
        self.ax.set_aspect('equal')
        plt.pause(0.01)