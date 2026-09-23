from barcgp.common.pytypes import *
from barcgp.controllers.utils.controllerTypes import *
from barcgp.dynamics.models.model_types import DynamicBicycleConfig

MDN_HISTORY = 10
MDN_HORIZON = 12 or 18
MDN_MODES = 3
MDN_STATE_DIM = 2  # 권장: s, e_lat
MDN_HIDDEN = 64
MDN_BATCH_SIZE = 128
MDN_LR = 1e-3