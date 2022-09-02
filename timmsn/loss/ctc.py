# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


from typing import List

import torch

from torch import nn
from torch.nn import functional as F


class CTCLossOld(nn.Module):
    ''' CTC on sequence predictions.

    Implemented as Module, i.e. the loss is the __call__ of an instance of the
    class.
    '''
    def __init__(
            self,
            blank_label: int,
            input_lengths,
            target_lengths,
            apply_log_softmax: bool = True,
            reduction: str = 'mean',
            zero_infinity: bool = True,
            ):
        super().__init__()

        self.input_lengths = input_lengths
        self.target_lengths = target_lengths
        self.ctc = nn.CTCLoss(blank=blank_label, reduction=reduction, zero_infinity=zero_infinity)
        self.apply_log_softmax = apply_log_softmax

    def forward(self, output, target):
        output = output.permute(1, 0, 2) # [B, Seq., Class] -> [Seq., B, Class]

        if self.apply_log_softmax:
            output = F.log_softmax(output, dim=-1)

        return self.ctc(output, target, self.input_lengths, self.target_lengths)


class CTCLoss(nn.Module):
    ''' CTC on sequence predictions.

    Implemented as Module, i.e. the loss is the __call__ of an instance of the
    class.
    '''
    def __init__(
            self,
            blank_label: int,
            width: int,
            num_classes: List[int],
            apply_log_softmax: bool = True,
            reduction: str = 'mean',
            zero_infinity: bool = True,
            ):
        super().__init__()

        self.blank = blank_label
        self.width = width
        self.num_classes = num_classes
        self.ctc = nn.CTCLoss(blank=blank_label, reduction=reduction, zero_infinity=zero_infinity)
        self.apply_log_softmax = apply_log_softmax

    def forward(self, output, target):
        batch_size = target.shape[0]
        input_lengths = torch.IntTensor(batch_size).fill_(self.width)
        target_lengths = torch.IntTensor([len(self.num_classes)] * batch_size)
        output = output.permute(1, 0, 2) # [B, Seq., Class] -> [Seq., B, Class]

        if self.apply_log_softmax:
            output = F.log_softmax(output, dim=-1)

        return self.ctc(output, target, input_lengths, target_lengths)
