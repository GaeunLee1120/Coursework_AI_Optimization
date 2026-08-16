"""
sanity_check.py — [0]~[4] (Info -> Representation -> Inference -> Generation -> Prediction) 검증용 스크립트.
Decision은 아직 없음(이번 범위 밖).

실제 RacingEnv로 에피소드를 굴려 (H, opp_ctx, tau_ego_actual, tau_opp_actual, p_true) 윈도우를 모으고,
스펙 [5]의 학습 루프(recon + beta*kl + lambda_sup*sup)로 전체 파이프라인이 실제로 도는지 확인한다.
"""
import numpy as np
import torch

from config import InfoConfig, RepConfig, InferConfig, GenConfig, PredConfig, SimConfig
from env import RacingEnv
from information import HistoryBuffer
from representation import Representation
from inference import Inference
from generation import Generation
from prediction import Prediction

HORIZON = GenConfig().horizon


def collect_dataset(n_episodes=30):
    """ 랜덤 성향의 상대에 대해 에피소드를 굴리며 학습에 필요한 윈도우들을 모은다. """
    env = RacingEnv(SimConfig(max_steps=120))
    history = HistoryBuffer(InfoConfig(), env.track)
    gen = Generation(GenConfig())

    Hs, ps, ctxs, tau_egos, tau_opps = [], [], [], [], []
    checked_generation = False

    for ep in range(n_episodes):
        obs = env.reset()
        history.reset()
        ego_s, ego_e, opp_s, opp_e, opp_v, opp_a, H_list, ctx_list = [], [], [], [], [], [], [], []

        for t in range(env.cfg.max_steps):
            history.push(obs["ego_state"], obs["opp_state"], obs["a_ego_prev"], obs["kappa"])

            if not checked_generation:
                cands = gen.generate(obs["ego_state"], obs["opp_state"], env.track)
                assert len(cands) <= 15
                for tau in cands:
                    assert tau.shape == (HORIZON, 2)
                print(f"[generation] candidates={len(cands)} (<=15 OK), shape={cands[0].shape}")
                checked_generation = True

            e = obs["ego_state"]; o = obs["opp_state"]
            H_list.append(history.get())
            ego_s.append(e.s); ego_e.append(e.e_lat)
            opp_s.append(o.s); opp_e.append(o.e_lat); opp_v.append(o.v); opp_a.append(o.a)
            ctx_list.append([env.track.delta_s(e.s, o.s), o.e_lat, o.v, o.a])

            obs, done, info = env.step(0.0, 0.0)   # 단순 등속/중앙유지 ego 정책 (데이터 수집용)
            if done:
                break

        n = len(ego_s)
        ego_s, ego_e = np.array(ego_s), np.array(ego_e)
        opp_s, opp_e = np.array(opp_s), np.array(opp_e)
        for t in range(n - HORIZON):
            Hs.append(H_list[t])
            ctxs.append(ctx_list[t])
            ps.append(env.opp_personality.copy())
            tau_egos.append(np.stack([ego_s[t:t + HORIZON], ego_e[t:t + HORIZON]], axis=1))
            tau_opps.append(np.stack([opp_s[t:t + HORIZON] - ego_s[t], opp_e[t:t + HORIZON]], axis=1))

    return (np.stack(Hs).astype(np.float32), np.stack(ps).astype(np.float32),
            np.stack(ctxs).astype(np.float32), np.stack(tau_egos).astype(np.float32),
            np.stack(tau_opps).astype(np.float32))


def main():
    torch.manual_seed(0)

    H_all, p_all, ctx_all, tau_ego_all, tau_opp_all = collect_dataset(n_episodes=30)
    print(f"[data] H={H_all.shape} p={p_all.shape} ctx={ctx_all.shape} "
          f"tau_ego={tau_ego_all.shape} tau_opp={tau_opp_all.shape}")

    # ---- [체크] delta_s 부호 / H 시간순 ----
    idx_ahead = np.argmax(H_all[:, -1, 0])
    print(f"[check] max delta_s(최근 스텝) = {H_all[idx_ahead, -1, 0]:.3f} (양수여야 상대가 앞)")
    H_early = H_all[0]
    print(f"[check] 초반 H 패딩 합계 = {np.abs(H_early[:8]).sum():.4f} (0에 가까워야 함)")

    H_t = torch.from_numpy(H_all)
    p_t = torch.from_numpy(p_all)
    ctx_t = torch.from_numpy(ctx_all)
    tau_ego_t = torch.from_numpy(tau_ego_all)
    tau_opp_t = torch.from_numpy(tau_opp_all)

    rep_cfg = RepConfig()
    infer_cfg = InferConfig(beta=0.05, lambda_sup=0.5)
    pred_cfg = PredConfig()
    rep = Representation(rep_cfg, z_dim=InfoConfig().z_dim)
    infer = Inference(infer_cfg, z_o_dim=rep_cfg.z_o_dim)
    pred = Prediction(pred_cfg, belief_dim=infer_cfg.belief_dim)

    # ---- [체크] forward shape + tau_ego_rel 상대좌표화 ----
    with torch.no_grad():
        h, z_O = rep(H_t[:4])
        mu, logvar = infer.encode(z_O)
        z_samples = infer.reparameterize(mu, logvar, K=pred_cfg.K)
        tau_opp_pred = pred(z_samples, ctx_t[:4], tau_ego_t[:4])
        print(f"[check] h={tuple(h.shape)} z_O={tuple(z_O.shape)} z_samples={tuple(z_samples.shape)} "
              f"tau_opp_pred={tuple(tau_opp_pred.shape)}")
        assert tau_opp_pred.shape == (4, pred_cfg.K, HORIZON, 2)

        tau_ego_rel = tau_ego_t[:4].clone()
        tau_ego_rel[..., 0] -= tau_ego_t[:4, 0:1, 0]
        print(f"[check] tau_ego_rel[:,0,0] = {tau_ego_rel[:, 0, 0].tolist()} (모두 0이어야 함)")

        z_samples2 = infer.reparameterize(mu, logvar, K=pred_cfg.K)
        print(f"[check] 재샘플링 시 값이 달라지는가: {not torch.allclose(z_samples, z_samples2)}")

    # ---- 학습 루프: loss = recon + beta*kl + lambda_sup*sup ----
    opt = torch.optim.Adam(list(rep.parameters()) + list(infer.parameters()) + list(pred.parameters()), lr=1e-3)
    N = H_t.shape[0]
    batch_size = 64
    n_steps = 400

    print("\n[train] representation+inference+prediction, loss = recon + beta*kl + lambda_sup*sup")
    first_recon = first_sup = last_recon = last_sup = None
    for step in range(n_steps):
        idx = torch.randint(0, N, (batch_size,))
        H_b, p_b, ctx_b = H_t[idx], p_t[idx], ctx_t[idx]
        tau_ego_b, tau_opp_b = tau_ego_t[idx], tau_opp_t[idx]

        h, z_O = rep(H_b)
        mu, logvar = infer.encode(z_O)
        z_samples = infer.reparameterize(mu, logvar, K=pred_cfg.K)
        tau_opp_pred = pred(z_samples, ctx_b, tau_ego_b)      # (B, K, T, 2)

        target = tau_opp_b.unsqueeze(1).expand(-1, pred_cfg.K, -1, -1)
        recon = ((tau_opp_pred - target) ** 2).mean()
        kl = infer.kl_loss(mu, logvar)
        sup = ((mu - p_b) ** 2).mean()
        loss = recon + infer_cfg.beta * kl + infer_cfg.lambda_sup * sup

        opt.zero_grad()
        loss.backward()
        opt.step()

        assert not torch.isnan(loss), "loss가 nan"

        if step == 0:
            first_recon, first_sup = recon.item(), sup.item()
        if step % 50 == 0 or step == n_steps - 1:
            print(f"  step {step:4d}  loss={loss.item():.4f}  recon={recon.item():.4f}  "
                  f"kl={kl.item():.4f}  sup={sup.item():.4f}")
        last_recon, last_sup = recon.item(), sup.item()

    print(f"\n[check] recon loss: {first_recon:.4f} -> {last_recon:.4f} "
          f"({'감소 OK' if last_recon < first_recon else '감소 안 함'})")
    print(f"[check] sup   loss: {first_sup:.4f} -> {last_sup:.4f} "
          f"({'감소 OK' if last_sup < first_sup else '감소 안 함'})")


if __name__ == "__main__":
    main()
