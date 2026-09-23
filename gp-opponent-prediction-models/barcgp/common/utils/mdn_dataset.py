import copy
import os
import pickle
import multiprocessing as mp
import time
import string
from dataclasses import dataclass, field
import random

import pynput
from typing import List, Tuple
import numpy as np
import scipy.interpolate

import matplotlib.pyplot as plt

from barcgp.common.pytypes import VehicleState, VehiclePrediction, ParametricPose, BodyLinearVelocity, VehicleActuation
from barcgp.common.tracks.radius_arclength_track import RadiusArclengthTrack
from barcgp.common.tracks.track_lib import CurveTrack, StraightTrack, ChicaneTrack
from barcgp.common.tracks.track import get_track
from barcgp.visualization.barc_plotter_qt import BarcFigure, GlobalPlotConfigs, VehiclePlotConfigs


class MDNTrajectoryDataset(Dataset):

    def __getitem__(self, idx):
        return {
            "history": ...,       # (M,F)
            "candidate": ...,     # (H,2)
            "target": ...,        # (H,2) 또는 (H,4)
            "valid_mask": ...,    # (H,)
            "episode_id": ...,
            "candidate_id": ...,
        }
