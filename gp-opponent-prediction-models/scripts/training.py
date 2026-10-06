#!/usr/bin/env python3
"""Train Representation and candidate-conditioned MDN from GP rollout pickles."""
# 데이터를 학습용, 검증용으로 나누고 
# batch와 epoch를 반복하며 controller를 호출한다.
# 검증 NLL이 가장 좋을 때 모델을 저장함

#! 어떤 데이터로 몇 번 반복할지 담당하는 함수
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
WORKSPACE = REPO.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORKSPACE))

from source_codes.representation import Representation
from barcgp.prediction.mdn_features import MDNTrajectoryDataset
from barcgp.prediction.mdn_controller import MDNController
from barcgp.prediction.mdn_models import CandidateConditionedMDN, MDNModelConfig
from barcgp.mdn_config import MDN_HISTORY, MDN_HORIZON
from barcgp.common.utils.file_utils import gp_dir, train_dir


# 실행 전에 필요한 값은 여기에서 바꾼다.
DATA_DIR = Path(train_dir)
CHECKPOINT_PATH = Path(gp_dir) / "mdn_checkpoint.pt"
EPOCHS = 20
BATCH_SIZE = 64
HISTORY_LEN = MDN_HISTORY
HORIZON = MDN_HORIZON
SEED = 0


def run_epoch(loader, controller, device, is_training):
    loss_sum = 0.0
    sample_count = 0

    for batch in loader:
        history = batch["history"].to(device)
        ego_candidates = batch["ego_candidates"].to(device)
        opponent_current = batch["opponent_current"].to(device)
        opponent_future = batch["opponent_future"].to(device)
        executed_candidate_idx = batch["executed_candidate_idx"].to(device)
        valid_mask = batch["valid_mask"].to(device)

        if is_training:
            batch_loss = controller.train_step(
                history,
                ego_candidates,
                opponent_current,
                opponent_future,
                executed_candidate_idx,
                valid_mask,
            )
        else:
            batch_loss = controller.validate_step(
                history,
                ego_candidates,
                opponent_current,
                opponent_future,
                executed_candidate_idx,
                valid_mask,
            )

        batch_size = len(history)
        loss_sum = loss_sum + batch_loss * batch_size
        sample_count = sample_count + batch_size

    return loss_sum / sample_count


def main():
    # 하위 폴더까지 찾아서 주행 데이터 파일을 모은다.
    paths = []
    for path in DATA_DIR.rglob("*.pkl"):
        paths.append(path)
    if len(paths) < 2:
        sys.exit("학습과 검증을 하려면 주행 데이터 파일이 최소 2개 필요합니다.")

    # 같은 episode ID의 정책별 주행은 학습 또는 검증 한쪽에만 넣는다.
    episode_ids = []
    for path in paths:
        if path.stem not in episode_ids:
            episode_ids.append(path.stem)

    if len(episode_ids) < 2:
        sys.exit("학습과 검증을 하려면 서로 다른 episode ID가 최소 2개 필요합니다.")

    # 먼저 순서를 맞춰야 같은 SEED에서 매번 같은 ID가 검증용으로 선택된다.
    episode_ids.sort()
    random.seed(SEED)
    random.shuffle(episode_ids)

    validation_count = len(episode_ids) // 5
    if validation_count == 0:
        validation_count = 1
    validation_ids = []
    for index in range(validation_count):
        validation_ids.append(episode_ids[index])

    train_paths = []
    val_paths = []
    for path in paths:
        if path.stem in validation_ids:
            val_paths.append(path)
        else:
            train_paths.append(path)

    train_data = MDNTrajectoryDataset(train_paths, HISTORY_LEN, HORIZON)
    val_data = MDNTrajectoryDataset(val_paths, HISTORY_LEN, HORIZON)
    if len(train_data) == 0 or len(val_data) == 0:
        sys.exit("사용할 수 있는 샘플이 없습니다. history 길이와 주행 데이터를 확인하세요.")

    train_loader = DataLoader(
        train_data,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    val_loader = DataLoader(
        val_data,
        batch_size=BATCH_SIZE,
    )

    # Representation에 전달할 설정값을 한 항목씩 정한다.
    rep_cfg = SimpleNamespace()
    rep_cfg.encoder = "gru"
    rep_cfg.gru_hidden = 64
    rep_cfg.h_dim = 32
    rep_cfg.z_o_dim = 8
    rep_cfg.use_current_skip = True
    representation = Representation(rep_cfg, z_dim=9)
    mdn_cfg = MDNModelConfig(
        h_dim=rep_cfg.h_dim,
        z_o_dim=rep_cfg.z_o_dim,
        horizon=HORIZON,
    )
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    representation = representation.to(device)
    mdn_model = CandidateConditionedMDN(mdn_cfg)
    mdn_model = mdn_model.to(device)
    controller = MDNController(representation, mdn_model, mdn_cfg)

    # 첫 검증 결과를 항상 저장할 수 있도록 무한대로 시작한다.
    best_val_nll = float("inf")
    for epoch in range(1, EPOCHS + 1):
        train_nll = run_epoch(train_loader, controller, device, is_training=True)
        val_nll = run_epoch(val_loader, controller, device, is_training=False)
        print("epoch:", epoch)
        print("  train NLL:", round(train_nll, 4))
        print("  val NLL:", round(val_nll, 4))
        if val_nll < best_val_nll:
            best_val_nll = val_nll
            CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
            controller.save_model(str(CHECKPOINT_PATH))


if __name__ == "__main__":
    main()
