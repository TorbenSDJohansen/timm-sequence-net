# -*- coding: utf-8 -*-
"""
Created on Fri Aug 20 17:20:47 2021

@author: sa-tsdj
"""


from torch import nn


class SequenceEstimator(nn.Module):
    ''' Creates a dense layer for each item in output_sizes with nodes defined
    by the items in output_sizes, then optionally applies a log_softmax to each
    layer.
    '''
    def __init__(self, input_size, output_sizes, log_softmax: bool = False):
        super(SequenceEstimator, self).__init__()

        for size in output_sizes:
            assert isinstance(size, int) and size > 0

        self.log_softmax = log_softmax
        self.fc_layers = nn.ModuleList(
            [nn.Linear(input_size, size) for size in output_sizes])

    def forward(self, x):
        x = [fc(x) for fc in self.fc_layers]

        if self.log_softmax:
            x = [nn.functional.log_softmax(x, dim=1) for x in x]

        x = tuple(x)

        return x
