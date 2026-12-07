#!/usr/bin/env python3


"""
파일 설명
Train Representation and candidate-conditioned MDN from GP rollout pickles.
- 데이터를 학습용, 검증용으로 나누고, batch와 epoch를 반복하며 controller를 호출한다.
- 그리고 검증 NLL이 가장 좋을 때 모델을 저장함
"""

import random
import sys
from pathlib import Path
from types import SimpleNamespace

# 2026-12-07 coursework용 수정: source_codes를 import하기 전에 프로젝트 경로를 먼저 등록.
# Make the sibling source_codes package available for direct script execution.
SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
WORKSPACE = REPO.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(WORKSPACE))

import torch
from torch.utils.data import DataLoader
from source_codes.representation import Representation
from barcgp.prediction.mdn_features import MDNTrajectoryDataset
from barcgp.prediction.mdn_controller import MDNController
from barcgp.prediction.mdn_models import CandidateConditionedMDN, MDNModelConfig
from barcgp.mdn_config import MDN_HISTORY, MDN_HORIZON
from barcgp.common.utils.file_utils import gp_dir, train_dir

# 폴더 관리 위한 경로 추가
#* Hyperparameters for training
# 2026-12-07 coursework용 수정: 이번 acados 시뮬레이션으로 생성·검사한 데이터 풀을 학습 입력으로 사용.
DATA_DIR = Path(train_dir) / "acados_pool_v1"
CHECKPOINT_PATH = Path(gp_dir) / "mdn_checkpoint.pt"
EPOCHS = 20
BATCH_SIZE = 64
HISTORY_LEN = MDN_HISTORY
HORIZON = MDN_HORIZON
SEED = 0


#! 어떤 데이터로 몇 번 반복할지 담당하는 함수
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

#! 데이터 로드 / 모델 생성 / 학습 반복 / 검증 / 체크포인트 저장 함수
def main():

    #* <데이터 로드 & 학습을 위한 조정> 
    # 하위 폴더까지 찾아서 주행 데이터 파일을 모은다.
    paths = []
    for path in DATA_DIR.rglob("*.pkl"):
        paths.append(path)
    if len(paths) < 2:
        sys.exit("학습과 검증을 하려면 주행 데이터 파일이 최소 2개 필요합니다.")

    # 같은 episode ID의 정책별 주행은 학습 또는 검증 한쪽에만 넣는다.
    # episode ID는 같은 초기 시나리오를 묶는 번호 (실제 데이터의 묶음 번호 목록)
    # Seed는 이 목록을 섞는 용도로만 쓰고, 실제 시뮬레이션에서 초기 시나리오를 결정하는 Seed와는 무관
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

    # Ratio 4:1로 학습용과 검증용으로 나눈다. (validation_ids는 검증용 ID 목록)
    # 고유 id의 20%를 검증용으로 쓴다. (섞인 목록의 앞에서 그 개수 만큼 뽑은 것이 validation_ids)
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

    # Train & Validation Dataset 생성
    train_data = MDNTrajectoryDataset(train_paths, HISTORY_LEN, HORIZON)
    val_data = MDNTrajectoryDataset(val_paths, HISTORY_LEN, HORIZON)

    # 빈 샘플 검사 (필터링 결과, 한쪽에 쓸 수 있는 샘플이 없으면 학습을 중단하는 검사)
    # len(train_data)는 파일 개수가 아니라 추출된 시점별 샘플 개수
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

    #* <학습 전 설정>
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

    #* <학습 반복>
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
            controller.save_model(str(CHECKPOINT_PATH))     # epoch : 학습용 전체 sample을 한 번씩 사용해 학습하는 한 바퀴


if __name__ == "__main__":
    main()
