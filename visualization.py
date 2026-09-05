"""
visualization.py — track을 세우고 그 위에서 굴러가는 차량을 그린다. 이거 굳이 필요없잖아 ????

지금까지 완성된 순서(Information -> Representation)를 따라 시각화도 처음부터 순차적으로 쌓는다.
Track: 오벌 실제 (x, y) 형상을 그린다.
Vehicle: 그 트랙 위에서 ego/opp와 Generation 후보 궤적을 그린다.

Prediction/Decision은 아직 안 만들었으므로 그리지 않는다. 모듈이 생기면 여기 이어서 추가한다.
"""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.transforms as transforms
from typing import Optional, List
import numpy as np


class Track:
    """ 오벌 트랙을 실제 (x, y) 평면에 그린다 (FrenetTrack.frenet_to_cartesian 기반). """
    def __init__(self, track):
        self.track = track

    def draw(self, ax):
        cl = self.track.centerline_xy
        left = self.track.offset_centerline_xy(self.track.half_width)
        right = self.track.offset_centerline_xy(-self.track.half_width)
        ax.plot(cl[:, 0], cl[:, 1], 'k--', linewidth=0.5)
        ax.plot(left[:, 0], left[:, 1], 'k-', linewidth=1)
        ax.plot(right[:, 0], right[:, 1], 'k-', linewidth=1)


class Vehicle:
    """ 트랙 위에서 굴러가는 차량 한 대 — 현재 위치 + (있으면) Generation 후보/선택 궤적 """
    def draw_state(self, ax, track, state, color, label):
        x, y, heading = track.frenet_to_cartesian(state.s, state.e_lat)
        rect = patches.Rectangle((-0.4, -0.15), 0.8, 0.3, color=color, label=label, zorder=5)
        t = transforms.Affine2D().rotate(heading).translate(x, y) + ax.transData
        rect.set_transform(t)
        ax.add_patch(rect)

    def draw_trajectory(self, ax, track, tau, **plot_kwargs):
        xy = np.array([track.frenet_to_cartesian(s, e)[:2] for s, e in tau])
        ax.plot(xy[:, 0], xy[:, 1], **plot_kwargs)

    def draw_candidates(self, ax, track, candidates: List[np.ndarray], selected_idx: Optional[int] = None):
        for i, tau in enumerate(candidates):
            if i == selected_idx:
                continue  # 선택된 건 별도로 강조해서 그림
            self.draw_trajectory(ax, track, tau, color='lightgray', linewidth=0.8, alpha=0.6)


# ============================================================
# Prediction / Decision — 아직 없음. 모듈이 생기면 여기부터 이어서 작성한다.
# ============================================================
# class Prediction: ...
# class Decision: ...


class Visualizer:
    def __init__(self, track):
        self.fig, self.ax = plt.subplots(figsize=(9, 9))
        self.track = track
        self.track_view = Track(track)
        self.vehicle = Vehicle()

    def draw_frame(self, ego_state, opp_state,
                   candidates=None, selected_idx=None, tau_selected=None, title=None):
        self.ax.clear()

        self.track_view.draw(self.ax)

        if candidates is not None:
            self.vehicle.draw_candidates(self.ax, self.track, candidates, selected_idx)

        if tau_selected is not None:
            self.vehicle.draw_trajectory(self.ax, self.track, tau_selected,
                                          color='green', linewidth=2.5, zorder=4, label='selected')

        self.vehicle.draw_state(self.ax, self.track, ego_state, 'blue', 'ego')
        self.vehicle.draw_state(self.ax, self.track, opp_state, 'red', 'opp')

        # 트랙 모양(oval/straight)에 상관없이 실제 centerline 범위 기준으로 여백을 잡는다
        hw = self.track.half_width
        cl = self.track.centerline_xy
        pad = hw + 1.0
        self.ax.set_xlim(cl[:, 0].min() - pad, cl[:, 0].max() + pad)
        self.ax.set_ylim(cl[:, 1].min() - pad, cl[:, 1].max() + pad)
        self.ax.set_xlabel('x [m]')
        self.ax.set_ylabel('y [m]')
        if title:
            self.ax.set_title(title, fontsize=10)
        self.ax.legend(loc='upper right', fontsize=8)
        self.ax.set_aspect('equal')
        plt.pause(0.01)

