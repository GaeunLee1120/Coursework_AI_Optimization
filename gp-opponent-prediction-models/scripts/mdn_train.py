#!/usr/bin/env python3
from barcgp.common.utils.file_utils import *
import numpy as np
import gpytorch
from barcgp.common.utils.scenario_utils import SampleGenerator, Sample
from barcgp.prediction.gpytorch_models import ExactGPModel, MultitaskGPModel, MultitaskGPModelApproximate, \
    IndependentMultitaskGPModelApproximate
from barcgp.prediction.gp_controllers import GPControllerApproximate

# policy_name = 'aggressive_blocking'
# policy_dir = os.path.join(train_dir, policy_name)
# scencurve_dir = os.path.join(policy_dir, 'curve')
# scenstraight_dir = os.path.join(policy_dir, 'straight')
# scenchicane_dir = os.path.join(policy_dir, 'chicane')

#! 작성필요한 것
# model state_dict
# optimizer state_dict
# normalization statistics
# model config
# data split/seed
# epoch
# validation loss


train_dataset = MDNTrajectoryDataset(...)
val_dataset = MDNTrajectoryDataset(...)

model = CandidateConditionedMDN(...)
optimizer = Adam(...)

for epoch:
    mean, sigma, rho, logits = model(history, candidate)

    pred_loss = trajectory_mixture_nll(...)
    aux_loss = state_aux_loss(...)

    loss = pred_loss + lambda_aux * aux_loss
    loss.backward()
    optimizer.step()

    validate()
    save_best_checkpoint()
