"""
@author: tsdj

"""


import os
import collections
import functools

from typing import List, Optional, Tuple

import torch

from torch import Tensor
from torch.nn import functional as F

from timm.models.helpers import load_state_dict


def rgetattr(obj, attr, *args):
    # https://stackoverflow.com/questions/31174295/getattr-and-setattr-on-nested-subobjects-chained-properties
    # Simple way to retrieve attributes of attributes (i.e. solve the problem
    # of nested objects). Useful to freeze (and unfreeze) layers that consists
    # of other layers.
    # This way, a PART of a submodule can be frozen. For example, if a module
    # contains a submodule for feature extraction, a submodule of the feature
    # extraction submodule can be frozen (rather than only the entire feature
    # extraction submodule)
    def _getattr(obj, attr):
        return getattr(obj, attr, *args)
    return functools.reduce(_getattr, [obj] + attr.split('.'))


def _trim_state_dict(state_dict: collections.OrderedDict, to_drop: List[str]):
    ''' Remove elements from state dict in-place.

    '''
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


def resize_pos_embed(
        posemb: Tensor,
        num_prefix_tokens: int,
        gs_old: Tuple[int, int],
        gs_new: Tuple[int, int],
        ):
    print('Resize position embedding grid-size from {} to {}'.format(gs_old, gs_new))
    posemb_prefix, posemb_grid = posemb[:, :num_prefix_tokens], posemb[0, num_prefix_tokens:]

    posemb_grid = posemb_grid.reshape(1, *gs_old, -1).permute(0, 3, 1, 2)
    posemb_grid = F.interpolate(posemb_grid, size=gs_new, mode='bicubic', align_corners=False)
    posemb_grid = posemb_grid.permute(0, 2, 3, 1).reshape(1, gs_new[0] * gs_new[1], -1)

    posemb = torch.cat([posemb_prefix, posemb_grid], dim=1) # pylint: disable=E1101

    return posemb


def load_checkpoint(
        model: torch.nn.Module,
        checkpoint_path: str,
        use_ema: bool = False,
        strict: bool = True,
        to_drop: Optional[List[str]] = None,
        tl_from_input_size: Optional[List[int]] = None,
        ):
    if os.path.splitext(checkpoint_path)[-1].lower() in ('.npz', '.npy'):
        assert to_drop is None, 'cannot partly drop modules from loading numpy checkpoint'
        # numpy checkpoint, try to load via model specific load_pretrained fn
        if hasattr(model, 'load_pretrained'):
            model.load_pretrained(checkpoint_path)
        else:
            raise NotImplementedError('Model cannot load numpy checkpoint')
        return

    state_dict = load_state_dict(checkpoint_path, use_ema)

    if tl_from_input_size is not None:
        # FIXME model inconsistency means "feature_extractor" and "encoder" are
        # both used to represent the same thing, depending on model. How to fix
        # this, such that this approach extends to cases where
        # "feature_extractor" is used instead of "encoder".
        if not hasattr(model, 'encoder'):
            err_str = 'Image size for model currently transfer learning from '
            err_str += f'specified {tl_from_input_size}, but model has no '
            err_str += 'attribute encoder, which at current state is required'

            raise AttributeError(err_str)

        num_prefix_tokens = 0 if rgetattr(model, 'encoder.no_embed_class') else rgetattr(model, 'encoder.num_prefix_tokens', 1)
        gs_old = (
            int(tl_from_input_size[-2] / model.encoder.patch_embed.patch_size[0]),
            int(tl_from_input_size[-1] / model.encoder.patch_embed.patch_size[1]),
            )

        state_dict['encoder.pos_embed'] = resize_pos_embed(
            posemb=state_dict['encoder.pos_embed'],
            num_prefix_tokens=num_prefix_tokens,
            gs_old=gs_old,
            gs_new=model.encoder.patch_embed.grid_size,
            )

    if to_drop is not None:
        _trim_state_dict(state_dict, to_drop)
        strict = False

    model.load_state_dict(state_dict, strict=strict)
