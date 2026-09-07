"""
데이터 수집
    - n_episodes, max_steps  : 고정

    - p = [aggressive, defensive, neutral] : 상대 성향 (discrete)
    
    - ego_policy 랜덤 믹스 : 40% 랜덤 candidate / 40% 휴리스틱(중앙선+충돌회피) / 20% 공격적(최대 진행량)
    
    - 저장은 에피소드 단위 → train/val 분할도 에피소드 단위 (스텝 단위로 자르면 정보 누수)
"""

# 학습 시킬려면 왜 필요한거지 데이터셋이?
# 데이터셋으로 학습시켜서 성향을 추론해낼 수 있는 도구를 학습시켜야한다
# 그러려면 정상적으로 전체 에피소드를 주행해낸 데이터들이 필요하므로
# scripted 성향을 가진 상대를 상대로 에피소드를 굴려서 데이터셋을 모으는 것이 필요하다
# 그래서 임의로 성향을 세팅하나? 랜덤하게 뽑아서 해야겠지
# 그렇게 모은 데이터셋을 가지고 representation+inference+prediction을 학습시키는 것이 train.py의 역할이다
# 아니 각각을 학습시켜야하지 않나? 
# 근데 loss가 통합되어있으니까 통합해서 학습시키는게 맞지 않나요? (representation+inference+prediction)
# 3개 모듈은 합쳐서 학습시키는게 맞음.



import argparse
import os
import time

import numpy as np
import torch

from config import (InfoConfig, RepConfig, InferConfig, GenConfig, PredConfig,
                     SimConfig, TrackConfig)
from env import RacingEnv, pick_candidate_placeholder
from information import HistoryBuffer
from representation import Representation
from inference import Inference
from generation import Generation
from prediction import Prediction

HORIZON = GenConfig().horizon


