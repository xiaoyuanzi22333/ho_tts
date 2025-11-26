# Copyright (c) 2020 Mobvoi Inc. (authors: Binbin Zhang)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import datetime
import logging
import os
import re
from collections import OrderedDict

import torch
import yaml


def load_checkpoint(model: torch.nn.Module, model_pth: str) -> dict:
    checkpoint = torch.load(model_pth, map_location='cpu')
    if 'model' in checkpoint:
        checkpoint = checkpoint['model'] 
    elif 'model_state_dict' in checkpoint:
        # 移除所有 'module.' 前缀（可能嵌套多层）
        cleaned_state_dict = {}
        for k, v in checkpoint['model_state_dict'].items():
            # 移除所有 'module.' 前缀，直到没有更多的前缀
            cleaned_key = k
            while cleaned_key.startswith('module.'):
                cleaned_key = cleaned_key[7:]  # 移除 'module.' (7个字符)
            if cleaned_key.startswith("inference_model."):
                continue
            if cleaned_key.startswith("gpt.wte.weight"):
                continue
            cleaned_state_dict[cleaned_key] = v
        checkpoint['model_state_dict'] = cleaned_state_dict
        checkpoint = checkpoint['model_state_dict']
        
    model.load_state_dict(checkpoint, strict=True)
    info_path = re.sub('.pth$', '.yaml', model_pth)
    configs = {}
    if os.path.exists(info_path):
        with open(info_path, 'r') as fin:
            configs = yaml.load(fin, Loader=yaml.FullLoader)
    return configs
