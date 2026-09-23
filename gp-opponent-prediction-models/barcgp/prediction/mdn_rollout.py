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
from abc import abstractmethod, ABC
from tqdm import tqdm
from torch.utils.data import DataLoader
from barcgp.common.utils.file_utils import *
from barcgp.common.utils.scenario_utils import SampleGenerator, Sample
from barcgp.common.pytypes import VehicleState, ParametricPose, VehicleActuation, VehiclePrediction
from barcgp.common.tracks.radius_arclength_track import RadiusArclengthTrack

# mdn_rollout.py

def integrate_state_deltas(initial_state, delta_means, delta_covariances):
    ...
