# NOTE (explodinator): modified from Tencent-Hunyuan/Hunyuan3D-Part (XPart/partgen/models/sonata,
# itself from facebookresearch/sonata, Apache-2.0). Changes are marked 'explodinator'.
# Copyright (c) Meta Platforms, Inc. and affiliates.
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


from .model import load, load_by_config

from . import model
from . import module
from . import structure
# explodinator: data.py (HF demo-data loader) not vendored
from . import transform
from . import utils
from . import registry

__all__ = [
    "load",
    "load_by_config",
    "model",
    "module",
    "structure",
    "transform",
    "registry",
    "utils",
]
