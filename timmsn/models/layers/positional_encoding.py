# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


import math

import torch

from torch import nn, Tensor


class PositionalEncoding(nn.Module):
    def __init__(
            self,
            emb_size: int,
            dropout: float,
            maxlen: int = 5000, # TODO tune/allow to pass arg
            ):
        super().__init__()
        den = torch.exp(- torch.arange(0, emb_size, 2) * math.log(10000) / emb_size) # pylint: disable=E1101
        pos = torch.arange(0, maxlen).reshape(maxlen, 1) # pylint: disable=E1101
        pos_embedding = torch.zeros((maxlen, emb_size)) # pylint: disable=E1101
        pos_embedding[:, 0::2] = torch.sin(pos * den) # pylint: disable=E1101
        pos_embedding[:, 1::2] = torch.cos(pos * den) # pylint: disable=E1101
        pos_embedding = pos_embedding.unsqueeze(-2)

        self.dropout = nn.Dropout(dropout)
        self.register_buffer('pos_embedding', pos_embedding)

    def forward(self, token_embedding: Tensor):
        return self.dropout(token_embedding + self.pos_embedding[:token_embedding.size(0), :])
