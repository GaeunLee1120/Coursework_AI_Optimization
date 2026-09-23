import array
import copy
import sys
from typing import Type, List

import time
import numpy as np
import torch
import gpytorch
from gpytorch.mlls import SumMarginalLogLikelihood
from matplotlib import pyplot as plt
from barcgp.common.utils.scenario_utils import SampleGenerator, Sample
from barcgp.common.pytypes import VehicleState, ParametricPose, VehicleActuation, VehiclePrediction
from barcgp.prediction.gpytorch_models import ExactGPModel, MultitaskGPModel, MultitaskGPModelApproximate, \
    IndependentMultitaskGPModelApproximate
from barcgp.prediction.abstract_gp_controller import GPController
from torch.utils.data import DataLoader
from tqdm import tqdm

# checkpoint load
# normalization load
# model inference
# candidate별 batch prediction
# Frenet covariance 생성
# device 관리

class MDNController:
    """학습용 wrapper."""

    def train_epoch(...)
    def validate_epoch(...)
    def save_model(...)
    def evaluate(...)


class MDNControllerTrained:
    """배포·simulation inference용."""

    def __init__(checkpoint, device)
    def predict_modes(history, ego_candidates)
    def get_prediction(...)



model = MDNControllerTrained(
    checkpoint_path,
    device="cuda",
)

prediction = model.predict_modes(
    history,
    ego_candidates,
)