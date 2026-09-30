#!/usr/bin/env python3
"""Train Representation and candidate-conditioned MDN from GP rollout pickles."""

import argparse
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORKSPACE))

from source_codes.representation import Representation
from barcgp.prediction.mdn_features import MDNTrajectoryDataset
from barcgp.prediction.mdn_controller import MDNController
from barcgp.prediction.mdn_models import CandidateConditionedMDN, MDNModelConfig
from barcgp.mdn_config import MDN_HISTORY, MDN_HORIZON


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", type=Path, help="Directory containing SimData .pkl rollouts")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--history-len", type=int, default=MDN_HISTORY)
    parser.add_argument("--horizon", type=int, default=MDN_HORIZON)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    paths = sorted(args.data_dir.rglob("*.pkl"))
    if len(paths) < 2:
        raise ValueError("Need at least two rollout files for training and validation")
    # Rollouts with the same episode ID across policies stay in one split.
    ids = sorted({path.stem for path in paths})
    if len(ids) < 2:
        raise ValueError("Need at least two episode IDs for a validation split")
    random.Random(args.seed).shuffle(ids)
    val_ids = set(ids[:max(1, len(ids) // 5)])
    train_paths = [p for p in paths if p.stem not in val_ids]
    val_paths = [p for p in paths if p.stem in val_ids]
    train_data = MDNTrajectoryDataset(train_paths, args.history_len, args.horizon)
    val_data = MDNTrajectoryDataset(val_paths, args.history_len, args.horizon)
    if not train_data or not val_data:
        raise ValueError("No usable samples; check history length and rollouts")
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)

    rep_cfg = SimpleNamespace(encoder="gru", gru_hidden=64, h_dim=32,
                              z_o_dim=8, use_current_skip=True)
    representation = Representation(rep_cfg, z_dim=9)
    mdn_cfg = MDNModelConfig(h_dim=rep_cfg.h_dim, z_o_dim=rep_cfg.z_o_dim,
                             horizon=args.horizon)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    controller = MDNController(
        representation.to(device), CandidateConditionedMDN(mdn_cfg).to(device), mdn_cfg
    )

    def run_epoch(loader, training):
        total, count = 0.0, 0
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            step = controller.train_step if training else controller.validate_step
            loss = step(**batch)
            size = batch["history"].shape[0]
            total += loss * size
            count += size
        return total / count

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_nll = run_epoch(train_loader, training=True)
        val_nll = run_epoch(val_loader, training=False)
        print(f"epoch {epoch}: train NLL={train_nll:.4f}, val NLL={val_nll:.4f}")
        if val_nll < best:
            best = val_nll
            args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
            controller.save_model(str(args.checkpoint))


if __name__ == "__main__":
    main()
