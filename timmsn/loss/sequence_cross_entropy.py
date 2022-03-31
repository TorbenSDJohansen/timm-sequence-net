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
        smoothness_loss = (-F.log_softmax(yhat, dim=-1)).mean(dim=-1)
        loss = self.confidence * nll + self.smoothing * smoothness_loss

        return loss.mean()

    def _forward_seq(self, yhat, y): # pylint: disable=C0103
        k = len(yhat)
        return sum([self._forward_ind(yhat[i], y[:, i]) for i in range(k)]) / k

    def forward(self, yhat, y): # pylint: disable=W0221, C0103, C0116
        if self.seq:
            return self._forward_seq(yhat, y)

        return self._forward_ind(yhat, y)


class LabelSmoothingSequenceCrossEntropyV2(LabelSmoothingSequenceCrossEntropy):
    ''' Implementation of `LabelSmoothingSequenceCrossEntropy`, but this one
    avoids broadcasting `nll` to dimension of `smoothness_loss`.
    '''
    def _forward_ind(self, yhat, y): # pylint: disable=C0103
        nll = self.cross_entropy(yhat, y)
        smoothness_loss = (-F.log_softmax(yhat, dim=-1)).mean(dim=-1)

        return self.confidence * nll + self.smoothing * smoothness_loss.mean()


class SoftTargetSequenceCrossEntropy(nn.Module):
    ''' Soft target cross entropy on sequence predictions.

    Implemented as Module, i.e. the loss is the __call__ of an instance of the
    class.

    Note that, if num_classes == [2, 4], targets will have shape
    [BATCH_SIZE, 2 + 4].

    Uses prediction to infer which parts of the target matrix belongs to which
    elements in the sequence. Then performs standard soft cross entropy
    calculation for each of the elements in the sequence.

    Finally scale (divide) by number of element in sequence, to match impl. of
    other losses (i.e. the "length invariance property").
    '''
    @staticmethod
    def _forward_ind(yhat: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = torch.sum(-target * F.log_softmax(yhat, dim=-1), dim=-1) # pylint: disable=E1101

        return loss.mean()

    def forward(self, yhat: tuple, target: torch.Tensor) -> torch.Tensor:
        k = len(yhat) # need for seq. len. norm. similar to other losses

        start_offset = 0
        total_loss = 0

        for yhat_ind in yhat:
            end = start_offset + yhat_ind.shape[1]
            total_loss += self._forward_ind(yhat_ind, target[:, start_offset:end])
            start_offset = end

        return total_loss / k


def _get_target_output():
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

    # output_close = (
    #     torch.Tensor([
    #         [10, 0, 5],
    #         [0, 0, 10],
    #         ]),
    #     torch.Tensor([
    #         [0, 10],
    #         [10, 0],
    #         ])
    #     )

    # output_even = (
    #     torch.Tensor([
    #         [1, 1, 1],
    #         [1, 1, 1],
    #         ]),
    #     torch.Tensor([
    #         [1, 1],
    #         [1, 1],
    #         ]),
    #     )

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

    return target, output, output_softmax, output_perfect


def _test():
    # Get tensors
    num_classes = [3, 2]
    target, output, output_softmax, output_perfect = _get_target_output()

    # Assert num_classes matches
    assert num_classes[0] == output[0].shape[1]
    assert num_classes[1] == output[1].shape[1]
    assert max(target[:, 0]) <= num_classes[0]
    assert max(target[:, 1]) <= num_classes[1]

    from timmsn.data.mixup import mixup_target
    target_mixup = mixup_target(target, num_classes , device='cpu')
    assert target_mixup.shape[1] == sum(num_classes)

    # Loss functions
    seq_cross_entropy = SequenceCrossEntropy()
    label_smooth_0_seq_cross_entropy = LabelSmoothingSequenceCrossEntropy(0.0, True)
    label_smooth_10_seq_cross_entropy = LabelSmoothingSequenceCrossEntropy(0.1, True)
    label_smooth_0_seq_cross_entropy_v2 = LabelSmoothingSequenceCrossEntropyV2(0.0, True)
    label_smooth_10_seq_cross_entropy_v2 = LabelSmoothingSequenceCrossEntropyV2(0.1, True)
    soft_target_seq_cross_entropy = SoftTargetSequenceCrossEntropy()

    # Test 1: Verify old impl. matches new. Note softmax targets in old impl.
    assert sequence_loss(output_softmax, target) == seq_cross_entropy(output, target)

    # Test 2: Verify label smooth with zero smoothing matches
    assert seq_cross_entropy(output, target) == label_smooth_0_seq_cross_entropy(output, target)

    # Test 3: Verify soft target versions matches (provided proper casting)
    assert seq_cross_entropy(output, target) == soft_target_seq_cross_entropy(output, target_mixup)

    # Test 4: Verify "perfect" prediction results in low loss
    assert torch.isclose(seq_cross_entropy(output_perfect, target), torch.Tensor([0.])) # pylint: disable=E1101
    assert torch.isclose(label_smooth_0_seq_cross_entropy(output_perfect, target), torch.Tensor([0.])) # pylint: disable=E1101
    assert torch.isclose(label_smooth_0_seq_cross_entropy_v2(output_perfect, target), torch.Tensor([0.])) # pylint: disable=E1101
    assert torch.isclose(soft_target_seq_cross_entropy(output_perfect, target_mixup), torch.Tensor([0.])) # pylint: disable=E1101

    # Test 5: Verify LabelSmoothingSequenceCrossEntropyV2 behaves similar to old impl.
    assert label_smooth_0_seq_cross_entropy_v2(output, target) == label_smooth_0_seq_cross_entropy(output, target)
    assert label_smooth_10_seq_cross_entropy_v2(output, target) == label_smooth_10_seq_cross_entropy(output, target)

    # loss_fn = SequenceCrossEntropy()
    # print('\nNew')
    # print(loss_fn(output, target))
    # print(loss_fn(output_close, target))
    # print(loss_fn(output_even, target))
    # print(loss_fn(output_perfect, target))

    # loss_fn_2 = LabelSmoothingSequenceCrossEntropy(0.0, True)
    # print('\nSmoothing, but with 0.0 smoothing.')
    # print(loss_fn_2(output, target))
    # print(loss_fn_2(output_close, target))
    # print(loss_fn_2(output_even, target))
    # print(loss_fn(output_perfect, target))

    # loss_fn_3 = LabelSmoothingSequenceCrossEntropy(0.1, True)
    # print('\nSmoothing with 0.1 smoothing.')
    # print(loss_fn_3(output, target))
    # print(loss_fn_3(output_close, target))
    # print(loss_fn_3(output_even, target))
    # print(loss_fn_3(output_perfect, target))


    # target_mixup = mixup_target(target, [3, 2], device='cpu')


if __name__ == '__main__':
    _test()
