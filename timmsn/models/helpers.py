# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


import os
import collections

from timm.models.helpers import load_state_dict


def _trim_state_dict(state_dict: collections.OrderedDict, to_drop: list):
    state_dict_keys = list(state_dict.keys())

    for module_to_drop in to_drop:
        print(f'Dropping module(s) {module_to_drop}.')
        if module_to_drop[-1] != '*':
            state_dict.pop(module_to_drop)
            continue

        prefix_len = len(module_to_drop) - 1
        for key in state_dict_keys:
            if key[:prefix_len] == module_to_drop[:prefix_len]:
                state_dict.pop(key)


def load_checkpoint(
        model, checkpoint_path: str,
        use_ema: bool = False, strict: bool = True, to_drop: list = None):
    if os.path.splitext(checkpoint_path)[-1].lower() in ('.npz', '.npy'):
        assert to_drop is None, 'cannot partly drop modules from loading numpy checkpoint'
        # numpy checkpoint, try to load via model specific load_pretrained fn
        if hasattr(model, 'load_pretrained'):
            model.load_pretrained(checkpoint_path)
        else:
            raise NotImplementedError('Model cannot load numpy checkpoint')
        return

    state_dict = load_state_dict(checkpoint_path, use_ema)

    if to_drop is not None:
        _trim_state_dict(state_dict, to_drop)
        strict = False

    model.load_state_dict(state_dict, strict=strict)
