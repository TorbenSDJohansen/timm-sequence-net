# -*- coding: utf-8 -*-
"""
Created on Fri Aug 20 16:08:07 2021

@author: sa-tsdj
"""


import torch
import torch.nn as nn
import torch.nn.functional as F


def sequence_loss(yhat, y): # pylint: disable=C0103, C0116
    k = len(yhat)
    return sum([F.nll_loss(yhat[i], y[:, i]) for i in range(k)]) / k


class SequenceCrossEntropy(nn.Module):
    def __init__(self):
        super(SequenceCrossEntropy, self).__init__()
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(self, x, target):
        k = len(x)
        losses = [self.cross_entropy(x[i], target[:, i]) for i in range(k)]
        loss = sum(losses) / k

        return loss


if __name__ == '__main__':
    # batch size 2, sequence lenght 2, first element 3 options, second element two options
    target = torch.Tensor([(0, 1), (2, 0)]).long()
    output = (
        torch.Tensor([
            [10, 5, -1],
            [5, 5, 4],
            ]),
        torch.Tensor([
            [2, 2],
            [-2, 10],
            ])
        )
    output_softmax = tuple([nn.functional.log_softmax(x, dim=1) for x in output])

    output_close = (
        torch.Tensor([
            [10, 0, 5],
            [0, 0, 10],
            ]),
        torch.Tensor([
            [0, 10],
            [10, 0],
            ])
        )

    output_even = (
        torch.Tensor([
            [1, 1, 1],
            [1, 1, 1],
            ]),
        torch.Tensor([
            [1, 1],
            [1, 1],
            ]),
        )

    print(sequence_loss(output, target))
    print(sequence_loss(output_softmax, target))

    loss_fn = SequenceCrossEntropy()
    print(loss_fn(output, target))
    print(loss_fn(output_close, target))
    print(loss_fn(output_even, target))
