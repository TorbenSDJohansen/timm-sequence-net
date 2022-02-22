# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


import torch

from torch import nn
from torch.nn import functional as F


def sequence_loss(yhat, y): # pylint: disable=C0103, C0116
    k = len(yhat)
    return sum([F.nll_loss(yhat[i], y[:, i]) for i in range(k)]) / k


class SequenceCrossEntropy(nn.Module):
    ''' Cross entropy on sequence predictions.

    Implemented as Module, i.e. the loss is the __call__ of an instance of the
    class.
    '''
    def __init__(self):
        super().__init__()
        self.cross_entropy = nn.CrossEntropyLoss()

    def forward(self, x, target): # pylint: disable=C0103, C0116
        k = len(x)
        losses = [self.cross_entropy(x[i], target[:, i]) for i in range(k)]
        loss = sum(losses) / k

        return loss


class LabelSmoothingSequenceCrossEntropy(torch.nn.Module):
    """
    Label smoothing cross entropy on normal and sequence predictions.

    Implemented as Module, i.e. the loss is the __call__ of an instance of the
    class.

    Note that this is slightly inspired by NVIDIA implementation:
        https://github.com/NVIDIA/DeepLearningExamples/blob/master/PyTorch/
        Classification/ConvNets/image_classification/smoothing.py

    Parameters
    ----------
    smoothing : float
        The share "smoothed away".
    seq : bool, optional
        Whether to work on a sequence or not. The default is True.

    Returns
    -------
    None.

    """
    def __init__(self, smoothing: float, seq: bool = True):
        assert 0 <= smoothing < 1
        assert isinstance(seq, bool)
        super().__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.seq = seq
        self.cross_entropy = nn.CrossEntropyLoss()

    def _forward_ind(self, yhat, y): # pylint: disable=C0103
        nll = self.cross_entropy(yhat, y)
        smoothness_loss = (-torch.nn.functional.log_softmax(yhat, dim=-1)).mean(dim=-1)
        loss = self.confidence * nll + self.smoothing * smoothness_loss

        return loss.mean()

    def _forward_seq(self, yhat, y): # pylint: disable=C0103
        k = len(yhat)
        return sum([self._forward_ind(yhat[i], y[:, i]) for i in range(k)]) / k

    def forward(self, yhat, y): # pylint: disable=W0221, C0103, C0116
        if self.seq:
            return self._forward_seq(yhat, y)

        return self._forward_ind(yhat, y)


class SoftTargetSequenceCrossEntropy(nn.Module):
    ''' Soft target cross entropy on sequence predictions.

    Implemented as Module, i.e. the loss is the __call__ of an instance of the
    class.

    Works by casting tuple of predictions to matrix: If num_classes == [2, 4],
    this matrix will have shapp [BATCH_SIZE, 2 + 4].

    The target will already have similar structure as a result of cutmix/mixup
    implementation.

    Then calculate loss using standard soft target cross entropy, imagining
    there are, in the current example, 2 + 4 classes.

    Finally scale (divide) by number of element in sequence, to match impl. of
    other losses.
    '''
    @staticmethod
    def _forward_ind(yhat: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = torch.sum(-target * F.log_softmax(yhat, dim=-1), dim=-1) # pylint: disable=E1101

        return loss.mean()

    def forward(self, yhat: tuple, target: torch.Tensor) -> torch.Tensor:
        k = len(yhat) # need for seq. len. norm. similar to other losses
        yhat_flat = torch.cat(yhat, axis=1) # pylint: disable=E1101

        return self._forward_ind(yhat_flat, target) / k


def _test():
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

    target = torch.Tensor([(0, 1)]).long()
    output = (
        torch.Tensor([
            [10, 5, -1],
            # [5, 5, 4],
            ]),
        torch.Tensor([
            [2, 2],
            # [-2, 10],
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

    output_perfect = (
        torch.Tensor([
            [100, 0, 0],
            [0, 0, 100],
            ]),
        torch.Tensor([
            [0, 100],
            [100, 0],
            ])
        )

    print('Old function style.')
    print(sequence_loss(output, target))
    print(sequence_loss(output_softmax, target))

    loss_fn = SequenceCrossEntropy()
    print('\nNew')
    print(loss_fn(output, target))
    print(loss_fn(output_close, target))
    print(loss_fn(output_even, target))
    print(loss_fn(output_perfect, target))

    loss_fn_2 = LabelSmoothingSequenceCrossEntropy(0.0, True)
    print('\nSmoothing, but with 0.0 smoothing.')
    print(loss_fn_2(output, target))
    print(loss_fn_2(output_close, target))
    print(loss_fn_2(output_even, target))
    print(loss_fn(output_perfect, target))

    loss_fn_3 = LabelSmoothingSequenceCrossEntropy(0.1, True)
    print('\nSmoothing with 0.1 smoothing.')
    print(loss_fn_3(output, target))
    print(loss_fn_3(output_close, target))
    print(loss_fn_3(output_even, target))
    print(loss_fn_3(output_perfect, target))


if __name__ == '__main__':
    _test()
