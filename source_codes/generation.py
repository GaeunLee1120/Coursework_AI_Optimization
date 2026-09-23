"""Ego-only, fixed-index five-trajectory lattice, aligned at t+dt,...,t+H*dt.

Retains Research_02/utils/quintic.py; this is not a Berkeley GP component.
The previous implementation included t=0 but paired it with a t+dt label and
used the opponent to filter candidates. Both contracts are corrected here.
"""
import numpy as np
from source_codes.config import GenConfig, VehicleConfig
from source_codes.utils.quintic import solve_quintic, evaluate_quintic


class Generation:
    def __init__(self, cfg: GenConfig, target_speed=3.0, veh=None):
        self.cfg, self.target_speed = cfg, target_speed
        self.veh = veh or VehicleConfig()

    def _build(self, ego_state, d, ratio):
        dt, H = self.cfg.dt, self.cfg.horizon
        duration = H * dt
        v = max(0.0, ego_state.v.v_long)
        vt = np.clip(self.target_speed * ratio, 0.2, self.veh.v_max)
        # Integrate a smooth speed transition instead of assuming current v is
        # already the terminal v. Zero-speed starts now have forward candidates.
        distance = (v + vt) * duration / 2
        s = solve_quintic((ego_state.p.s, v, 0.0),
                          (ego_state.p.s + distance, vt, 0.0), duration)
        lateral_v = v * np.sin(ego_state.p.e_psi) + ego_state.v.v_tran
        e = solve_quintic((ego_state.p.x_tran, lateral_v, 0.0), (d, 0., 0.), duration)
        return np.array([[evaluate_quintic(s, k*dt), evaluate_quintic(e, k*dt)]
                         for k in range(1, H+1)], dtype=np.float32)

    def generate_all(self, ego_state, opp_state=None, track=None):
        """opp_state is a compatibility argument and intentionally unused.

        Needs ego's current velocity/heading and map, not merely (x,y), to
        construct dynamically plausible trajectories. No future/OV data used.
        """
        if track is None:
            raise ValueError("A track map is required")
        candidates = np.stack([self._build(ego_state, d, r)
                              for d in self.cfg.lateral_offsets
                              for r in self.cfg.speed_ratios])
        mask = np.array([self._feasible(c, ego_state, track) for c in candidates])
        emergency = not mask.any()
        if emergency:
            # A forced emergency action, NOT a claim this path is feasible.
            # Controller receives emergency=True and applies braking; mask keeps
            # Categorical defined and prevents selecting arbitrary invalid logits.
            idx = len(mask)//2
            t = np.arange(1, self.cfg.horizon+1)*self.cfg.dt
            v = max(ego_state.v.v_long, 0.)
            stop_t = min(v/abs(self.veh.min_accel), t[-1])
            elapsed = np.minimum(t, stop_t)
            candidates[idx, :, 0] = ego_state.p.s + v*elapsed + .5*self.veh.min_accel*elapsed**2
            candidates[idx, :, 1] = ego_state.p.x_tran
            mask[idx] = True
        return dict(candidates=candidates, mask=mask, emergency=emergency)

    def generate(self, ego_state, opp_state=None, track=None):
        out = self.generate_all(ego_state, opp_state, track)
        return list(out['candidates'][out['mask']])

    def _feasible(self, tau, state, track):
        dt, veh = self.cfg.dt, self.veh
        if (np.abs(tau[:, 1]) > track.track_width/2-veh.width/2-.03).any():
            return False
        points = np.vstack([[state.p.s, state.p.x_tran], tau])
        v = np.diff(points[:, 0])/dt
        accel = np.diff(np.r_[state.v.v_long, v])/dt
        if (v < -.01).any() or (v > veh.v_max+.01).any():
            return False
        if (accel > veh.max_accel+.2).any() or (accel < veh.min_accel-.2).any():
            return False
        xy = np.array([track.local_to_global((s, e, 0))[:2] for s, e in points])
        dxy = np.diff(xy, axis=0)
        distance = np.linalg.norm(dxy, axis=1)
        if (distance < 1e-4).any():
            return False
        heading = np.unwrap(np.arctan2(dxy[:, 1], dxy[:, 0]))
        curvature = np.diff(heading)/np.maximum((distance[1:]+distance[:-1])/2, 1e-3)
        return bool((np.abs(curvature) <= 1/self.cfg.min_turn_radius).all()
                    and (v[1:]**2*np.abs(curvature) <= self.cfg.max_lateral_accel).all())
