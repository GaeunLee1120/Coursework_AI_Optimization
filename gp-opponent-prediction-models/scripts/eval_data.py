#!/usr/bin/env python3
"""
Script that evaluates and visualizes post-processed data
"""
from barcgp.common.utils.file_utils import *
import os
from pathlib import Path
import colorsys
import numpy as np
from barcgp.common.utils.scenario_utils import PostprocessData
import matplotlib.pyplot as plt

from scipy.ndimage.filters import gaussian_filter
import matplotlib.cm as cm
import matplotlib.colors as mcolors

# MDN 추가: 비교 평가에서 생성한 두 트랙의 MDN 주행을 함께 읽는다.
# mdn_gen_evaluation_data.py의 POLICY / TRACK_TYPES와 경로를 맞춘다.
MDN_EVAL_PATHS = (
    Path(eval_dir) / 'aggressive_blocking' / 'curve' / 'MDN',
    Path(eval_dir) / 'aggressive_blocking' / 'chicane' / 'MDN',
)
MDN_RUN_SIM_PATH = Path(gp_dir) / 'mdn_run_sim.pkl'  # 단일 시험 주행도 읽을 수 있다.
# MDN 추가: 트랙 폭 0.75m에 맞춰 miss 판정 거리를 실험 전에 고정한다.
MISS_DISTANCE_M = 0.30


def mdn_prediction_metrics(rollout, miss_distance_m=MISS_DISTANCE_M):
    """실행한 ego 후보의 MDN 예측과 실제 상대 미래를 비교한다."""
    if miss_distance_m <= 0:
        raise ValueError('miss_distance_m must be positive')
    required = ('mdn_conditioned_predictions', 'mdn_chosen_indices', 'tar_states')
    if any(not hasattr(rollout, name) for name in required):
        raise ValueError('MDN 예측과 선택 후보 index가 저장된 EvalData가 필요합니다')

    scores = {'NLL': [], 'ADE': [], 'FDE': [],
              'minADE': [], 'minFDE': [], 'miss_rate': []}
    for t, candidates in enumerate(rollout.mdn_conditioned_predictions):
        if candidates is None:
            continue  # MDN은 새 후보를 만든 시점에만 전체 mode를 저장한다.
        chosen = rollout.mdn_chosen_indices[t]
        modes = candidates[chosen].opponent_modes
        horizon = len(modes[0].prediction.s) - 1  # 0번은 현재, 1..H가 미래다.
        if t + horizon >= len(rollout.tar_states):
            continue  # 모든 지표를 같은 H스텝에서 비교하려고 짧은 끝부분은 제외한다.

        future = rollout.tar_states[t + 1:t + horizon + 1]
        truth_xy = np.array([[state.x.x, state.x.y] for state in future], dtype=float)
        truth_sey = np.array([[state.p.s, state.p.x_tran] for state in future], dtype=float)
        weights = np.array([mode.probability for mode in modes], dtype=float)
        if not np.all(np.isfinite(weights)) or np.any(weights < 0) or weights.sum() <= 0:
            raise ValueError('MDN mode probabilities must be finite and nonnegative')
        weights /= weights.sum()

        errors, mode_log_prob = [], []
        for mode in modes:
            prediction = mode.prediction
            # ADE/FDE: 트랙의 s가 랩 경계에서 돌아갈 수 있으므로 전역 x,y 거리로 계산한다.
            pred_xy = np.column_stack((prediction.x[1:horizon + 1],
                                       prediction.y[1:horizon + 1]))
            errors.append(np.linalg.norm(pred_xy - truth_xy, axis=-1))

            # NLL: 학습 loss와 같이 독립 (s, x_tran) Gaussian의 시점별
            # log probability를 더하고, 마지막에 mode 확률을 한 번 반영한다.
            mean = np.column_stack((prediction.s[1:horizon + 1],
                                    prediction.x_tran[1:horizon + 1]))
            covariance = np.asarray(prediction.sey_cov)[1:horizon + 1]
            variance = np.diagonal(covariance, axis1=-2, axis2=-1)
            if np.any(variance <= 0) or not np.all(np.isfinite(variance)):
                raise ValueError('MDN Gaussian variance must be finite and positive')
            diff = truth_sey - mean
            mode_log_prob.append(-0.5 * np.sum(
                diff ** 2 / variance + np.log(variance) + np.log(2 * np.pi)
            ))

        errors = np.asarray(errors)  # [K, H]
        mode_log_prob = np.asarray(mode_log_prob)  # [K]
        log_weights = np.full(len(weights), -np.inf)
        positive = weights > 0
        log_weights[positive] = np.log(weights[positive])
        joint = log_weights + mode_log_prob
        largest = np.max(joint)
        top_mode = int(np.argmax(weights))
        # logsumexp로 작은 확률들을 안정적으로 합친다.
        scores['NLL'].append(-(largest + np.log(np.exp(joint - largest).sum())))
        scores['ADE'].append(errors[top_mode].mean())
        scores['FDE'].append(errors[top_mode, -1])
        scores['minADE'].append(errors.mean(axis=1).min())
        scores['minFDE'].append(errors[:, -1].min())
        # 모든 mode가 적어도 한 시점에서 기준 거리를 넘으면 miss다.
        scores['miss_rate'].append(float(errors.max(axis=1).min() > miss_distance_m))

    if not scores['NLL']:
        raise ValueError('미래 H스텝이 모두 있는 MDN 평가 샘플이 없습니다')
    result = {name: float(np.mean(values)) for name, values in scores.items()}
    result['samples'] = len(scores['NLL'])
    return result


def print_mdn_prediction_metrics(locations):
    """저장된 MDN rollout 파일/폴더들을 읽어 샘플별 지표를 표시한다."""
    paths = []
    for location in locations:
        paths.extend(sorted(location.rglob('*.pkl')) if location.is_dir() else [location])
    totals = {name: 0.0 for name in ('NLL', 'ADE', 'FDE', 'minADE', 'minFDE', 'miss_rate')}
    sample_count = 0
    for rollout_path in paths:
        rollout = pickle_read(str(rollout_path))
        try:
            result = mdn_prediction_metrics(rollout)
        except ValueError as exc:
            if str(exc) != '미래 H스텝이 모두 있는 MDN 평가 샘플이 없습니다':
                raise
            continue  # MPCC 조기 종료로 완전한 미래 구간이 없는 주행은 제외한다.
        sample_count += result['samples']
        for name in totals:
            totals[name] += result[name] * result['samples']
    if sample_count == 0:
        raise ValueError('MDN 평가 파일이 없습니다')
    print(f'MDN prediction ({sample_count} plan-start samples, miss>{MISS_DISTANCE_M:.2f} m)')
    for name, total in totals.items():
        print(f'  {name}: {total / sample_count:.4f}')


# 50%/90% coverage
# mode utilization
# weight entropy
# calibration
# inference time

# MDN 추가: 전체 승률/충돌 표. 트랙별 지도 그래프를 보려면
# aggressive_blocking/curve/summary.pkl 등으로 바꾼다.
post_data = os.path.join(eval_dir, 'aggressive_blocking/aggressive_blocking.pkl')

def print_overview(data):
    avg_delta_s_print = ["AVG Delta S - "]
    w = ["Wins - "]
    wr = ["Win Rate - "]
    wr_nc = ["Win Rate nc - "]
    ct = ["Crashes total - "]
    ctr = ["Crashes total rate - "]
    lt_ = ["Left track rate - "]
    us = ["AVG u_s - "]
    ua = ["AVG u_a - "]
    ua_min = ["AVG Min u_a - "]
    '''lat_rmse_ = ["Lateral RMSE - "]
    long_rmse_ = ["Longitudinal RMSE - "]'''
    ego_infeasible = ["Ego Infeas - "]
    tv_infeasible = ["TV Infeas - "]
    for i in data:
        avg_delta_s_print.extend([i + ": ", "{:.3f}".format(data[i].avg_delta_s)])
        w.extend([i + ": ", data[i].num_wins])
        wr.extend([i + ": ", "{:.3f}".format(data[i].win_rate)])
        wr_nc.extend([i + ": ", "{:.3f}".format(data[i].win_rate_nc)])
        ct.extend([i + ": ", data[i].num_crashes])
        ctr.extend([i + ": ", "{:.3f}".format(data[i].crash_rate)])
        lt_.extend([i + ": ", "{:.3f}".format(data[i].left_track_rate)])
        us.extend([i + ": ", "{:.3f}".format(data[i].avg_abs_steer)])
        ua.extend([i + ": ", "{:.3f}".format(data[i].avg_a)])
        ua_min.extend([i + ": ", "{:.3f}".format(data[i].avg_min_a)])
        tv_infeasible.extend([i + ": ", "{:.3f}".format(data[i].tv_inf_rate)])
        ego_infeasible.extend([i + ": ", "{:.3f}".format(data[i].ego_inf_rate)])
    print(*avg_delta_s_print)
    print(*w)
    print(*wr)
    print(*wr_nc)
    print(*ct)
    print(*ctr)
    print(*lt_)
    print(*us)
    print(*ua)
    print(*ua_min)
    print(*ego_infeasible)
    print(*tv_infeasible)


def plot_heatmap(data_win, data_crash, color_map_win, color_map_crash, track):
    fig, ax = plt.subplots()
    track.plot_map(ax)
    heatmap, xedges, yedges = np.histogram2d(data_win[0], data_win[1], range=(
        [track.track_extents['x_min'], track.track_extents['x_max']],
        [track.track_extents['y_min'], track.track_extents['y_max']]), bins=1000)
    heatmap_c, xedges_c, yedges_c = np.histogram2d(data_crash[0], data_crash[1], range=(
        [track.track_extents['x_min'], track.track_extents['x_max']],
        [track.track_extents['y_min'], track.track_extents['y_max']]), bins=1000)
    heatmap = gaussian_filter(heatmap, sigma=10)
    heatmap_c = gaussian_filter(heatmap_c, sigma=10)
    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]
    ax.imshow(heatmap.T, extent=extent, origin='lower', cmap=color_map_win)
    ax.imshow(heatmap_c.T, extent=extent, origin='lower', cmap=color_map_crash)
    ax.legend()
    plt.show()


def get_colors(data):
    # MDN 추가: 예측기 종류마다 개수가 달라져도 각 행에 색 하나를 준다.
    color_sets = [plt.get_cmap('tab20')(i % 20)[:3] for i in range(len(data))]
    return color_sets, len(data)


def plot_pred_accuracy(data, color_sets, num_classes):
    import seaborn as sns
    names = [i for i in data]
    plt.subplot(1, 2, 1)
    plt.xlabel("Lateral error (m)")
    # TODO Merge Classes
    for id, i in enumerate(names):
        # plt.hist(np.array(data[i].lateral_errors), color=[color_sets[id][0], color_sets[id][1], color_sets[id][2], 0.5], bins=100)
        sns.distplot(data[i].lateral_errors, color=color_sets[id], hist=False)
    plt.legend(names)
    '''plt.ylim((0, 50))
    plt.xlim((-0.5, 0.5))'''

    plt.subplot(1, 2, 2)
    plt.xlabel("Longitudinal error (m)")
    for id, i in enumerate(names):
        # plt.hist(np.array(data[i].longitudinal_errors), color=[color_sets[id][0], color_sets[id][1], color_sets[id][2], 0.5], bins=100)
        sns.distplot(data[i].longitudinal_errors, color=color_sets[id], hist=False)
    plt.show()

def compare(run1:PostprocessData, run2:PostprocessData, wins=True):
    if wins:
        return list(set(run1.win_ids).difference(run2.win_ids))
    return list(set(run1.crash_ids).difference(run2.crash_ids))

def main(args=None):
    # MDN 추가: 저장된 예측 궤적을 실제 미래와 비교한 값을 먼저 표시한다.
    mdn_paths = [path for path in MDN_EVAL_PATHS if path.exists()]
    if mdn_paths:
        print_mdn_prediction_metrics(mdn_paths)
    elif MDN_RUN_SIM_PATH.exists():
        print_mdn_prediction_metrics([MDN_RUN_SIM_PATH])
    if not os.path.isfile(post_data):
        return  # 기존 GP 후처리 결과가 아직 없다면 MDN 지표만 출력한다.
    data = pickle_read(post_data)
    print_overview(data)
    track = next(iter(data.values())).track
    # MDN 추가: curve/chicane 합계 비교표에는 단일 track 지도가 없으므로
    # 승률/충돌 표를 출력한 뒤 트랙별 위치 그림은 생략한다.
    if track is None:
        return
    color_sets, num_classes = get_colors(data)
    colors = [(1, 0, 0, 2*(-0.5 + 1/(1 + np.exp(-c)))) for c in np.linspace(0, 20, 100)]
    cmapred = mcolors.LinearSegmentedColormap.from_list('mycmap', colors, N=100)
    colors = [(0, 0, 1, c) for c in np.linspace(0, 1, 100)]

    cmapblue = mcolors.LinearSegmentedColormap.from_list('mycmap', colors, N=100)
    test_name = 'NLMPC_01'
    gp_half_name = 'GP_5' if 'GP_5' in data else 'GP_5 '
    plot_heatmap([data[test_name].overtake_x, data[test_name].overtake_y], [data[test_name].crash_x, data[test_name].crash_y],
                 cmapblue, cmapred, track)
    plot_pred_accuracy(data, color_sets, num_classes)
    a = compare(data['NLMPC_01'], data[gp_half_name], wins=True)
    print("NLMPC Win but not GP win:", len(a), a)
    print(data[gp_half_name].crash_ids_ego)
    print(len(data[gp_half_name].crash_ids_ego), len(data[gp_half_name].crash_ids_tv))
    print(len(data['NLMPC_01'].crash_ids_ego), len(data['NLMPC_01'].crash_ids_tv))
    # print(compare(data['GP01'], data['NLMPC_01']))
    b = set(a).difference(data[gp_half_name].crash_ids_tv)
    print("NLMPC Win but not GP win without GP crashes:", len(b))
    print(b)
    print("GP Win but not NLMPC win without NLMPC crashes:", len(set(compare(data[gp_half_name], data['NLMPC_01'], wins=True)).difference(data['NLMPC_01'].crash_ids_tv)))


if __name__ == '__main__':
    main()
