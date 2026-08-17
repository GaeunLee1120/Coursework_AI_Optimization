"""
predictor_gif.py — train.py로 학습한 체크포인트를 불러와, 한 에피소드를 굴리면서
매 스텝 "상대의 K개 예측 갈래"를 그려 GIF로 저장한다.

marl_research/simulation_evaluation.py의 record_episode 패턴(matplotlib 프레임을
numpy 배열로 캡처해서 이어붙이는 방식)을 참고했다. imageio 대신 이미 설치돼 있는
Pillow로 GIF를 저장한다.

검증 방법: 프레임 t에서 그려진 주황색 예측 갈래가, 애니메이션이 진행되면서
빨간 opp 박스가 실제로 지나가는 자리와 겹치는지 눈으로 비교한다.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from config import InfoConfig, RepConfig, InferConfig, GenConfig, PredConfig, SimConfig, TrackConfig
from env import RacingEnv, pick_candidate_placeholder
from information import HistoryBuffer
from representation import Representation
from inference import Inference
from generation import Generation
from prediction import Prediction
from visualization import Visualizer
from train import _candidate_to_action

HORIZON = GenConfig().horizon


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, default="checkpoints/predictor_best.pt")
    p.add_argument("--track-shape", type=str, default=None,
                    help="비우면 체크포인트에 저장된 학습 설정을 따라감")
    p.add_argument("--opp-type", type=str, default=None,
                    help="conservative|neutral|aggressive|blocker (기본: 랜덤)")
    p.add_argument("--max-steps", type=int, default=150)
    p.add_argument("--stride", type=int, default=1, help="몇 스텝마다 한 프레임 찍을지")
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="figs/prediction.gif")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    train_args = ckpt.get("args", {})
    print(f"[ckpt] {args.ckpt}  epoch={ckpt.get('epoch')}  val_loss={ckpt.get('val_loss'):.4f}")

    track_shape = args.track_shape or train_args.get("track_shape", "oval")
    rep_cfg, infer_cfg, pred_cfg = RepConfig(), InferConfig(), PredConfig()
    rep = Representation(rep_cfg, z_dim=InfoConfig().z_dim)
    infer = Inference(infer_cfg, z_o_dim=rep_cfg.z_o_dim)
    pred = Prediction(pred_cfg, belief_dim=infer_cfg.belief_dim)
    rep.load_state_dict(ckpt["rep"])
    infer.load_state_dict(ckpt["infer"])
    pred.load_state_dict(ckpt["pred"])
    rep.eval(); infer.eval(); pred.eval()

    track_cfg = TrackConfig(shape=track_shape)
    env = RacingEnv(SimConfig(max_steps=args.max_steps), track_cfg=track_cfg)
    gen = Generation(GenConfig())
    history = HistoryBuffer(InfoConfig(), env.track)

    if args.opp_type:
        obs = env.reset(opp_type=args.opp_type, seed=args.seed)
    else:
        obs = env.reset(seed=args.seed)
    print(f"[episode] track={track_shape}  opp_type={env.opp_type}  p_true={env.opp_personality.round(3)}")

    vis = Visualizer(env.track)
    frames = []

    for t in range(env.cfg.max_steps):
        history.push(obs["ego_state"], obs["opp_state"], obs["a_ego_prev"], obs["kappa"])
        e, o = obs["ego_state"], obs["opp_state"]

        cands = gen.generate(e, o, env.track)
        tau_sel, sel_idx = pick_candidate_placeholder(cands, e, o, env.cfg.dt)

        tau_opp_pred_abs, mu_np = None, None
        if cands:
            H_t = torch.from_numpy(history.get()).unsqueeze(0).float()
            opp_ctx_t = torch.tensor([[env.track.delta_s(e.s, o.s), o.e_lat, o.v, o.a]],
                                      dtype=torch.float32)
            tau_ego_t = torch.from_numpy(tau_sel).unsqueeze(0).float()
            with torch.no_grad():
                _, z_O = rep(H_t)
                mu, logvar = infer.encode(z_O)
                z_samples = infer.reparameterize(mu, logvar, K=pred_cfg.K)
                tau_opp_pred = pred(z_samples, opp_ctx_t, tau_ego_t)[0].numpy()  # (K,18,2)
            tau_opp_pred_abs = tau_opp_pred.copy()
            tau_opp_pred_abs[..., 0] += e.s
            mu_np = mu.numpy()[0]

        title = f"t={t}  opp={env.opp_type}  p_true={env.opp_personality.round(2)}"
        if mu_np is not None:
            title += f"  belief_mu={mu_np.round(2)}"
        vis.draw_frame(e, o, candidates=cands, selected_idx=sel_idx, tau_selected=tau_sel, title=title)

        if tau_opp_pred_abs is not None:
            for k in range(tau_opp_pred_abs.shape[0]):
                vis.vehicle.draw_trajectory(vis.ax, env.track, tau_opp_pred_abs[k],
                                             color="orange", linewidth=1.2, alpha=0.7,
                                             label="opp predicted" if k == 0 else None)
            vis.ax.legend(loc="upper right", fontsize=8)

        if t % args.stride == 0:
            vis.fig.canvas.draw()
            w, h = vis.fig.canvas.get_width_height()
            frame = np.frombuffer(vis.fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
            frames.append(Image.fromarray(frame))

        # ego는 매 스텝 그 순간 최선 후보(tau_sel)를 그대로 실행 (Decision 없으니 임시 휴리스틱)
        if cands:
            a_cmd, e_target = _candidate_to_action(tau_sel, e, env.cfg.dt)
        else:
            a_cmd, e_target = 0.0, e.e_lat
        obs, done, info = env.step(a_cmd, e_target)
        if done:
            print(f"[episode] step {t}에서 종료 (collision={info['collision']})")
            break

    plt.close(vis.fig)
    if not frames:
        print("[warn] 프레임이 없어서 GIF를 만들지 못했습니다")
        return

    frames[0].save(args.out, save_all=True, append_images=frames[1:],
                    duration=int(1000 / args.fps), loop=0)
    print(f"[saved] {args.out}  ({len(frames)} frames)")


if __name__ == "__main__":
    main()
