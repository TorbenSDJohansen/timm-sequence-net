# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


import torch

from torch import Tensor


def mask_mixer(
        out_x: Tensor,
        out_y: Tensor,
        weights: Tensor,
        mask_prob_x: float,
        mask_prob_y: float,
        ):
    ''' Input tensors are assumed to be of shape [batch, vocab, seq]
    '''
    batch_size = out_x.size(0)
    weights = weights.expand(batch_size, weights.size(0)).transpose(0, 1).clone()

    roll = torch.rand(batch_size) # pylint: disable=E1101
    mask_x = roll < mask_prob_x
    mask_y = (roll < (mask_prob_x + mask_prob_y)) & ~mask_x

    weights[:, mask_x] = 0
    weights[:, mask_y] = 1

    out_x = out_x.permute(1, 2, 0)
    out_y = out_y.permute(1, 2, 0)

    out = out_x * weights + out_y * (1 - weights)
    out = out.permute(2, 0, 1)

    return out
