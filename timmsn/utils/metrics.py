# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


from itertools import groupby

import torch

from torch import Tensor


def sequence_accuracy(output, target): # pylint: disable=C0116
    accs = []
    status = []

    for i in range(len(output)): # pylint: disable=C0200
        yhat_current = torch.argmax(output[i], dim=1) # pylint: disable=E1101
        y_current = target[:, i]

        nb_correct = (y_current.eq(yhat_current)).sum().double()
        acc_current = nb_correct / len(y_current)

        accs.append(acc_current)
        status.append((y_current == yhat_current).reshape((*y_current.shape, 1)))

    status = torch.cat(status, axis=1) # pylint: disable=E1101
    seq_acc = 100 * status.all(axis=1).float().mean()
    token_acc = 100 * status.float().mean()

    return seq_acc, token_acc


def ctc_sequence_accuracy(output, target, blank_label: int): # pylint: disable=C0116
    max_idx = torch.argmax(output, dim=2).detach().cpu().numpy() # pylint: disable=E1101
    seq_len = target.shape[1]
    stripped_max_idx = []

    for i in range(len(target)):
        prediction = [c for c, _ in groupby(max_idx[i]) if c != blank_label]
        pred_len = len(prediction)

        if pred_len < seq_len:
            prediction.extend([-1] * (seq_len - pred_len))
        elif pred_len > seq_len:
            prediction = prediction[:seq_len]

        stripped_max_idx.append(prediction)

    stripped_pred = torch.IntTensor(stripped_max_idx, device='cpu') # pylint: disable=E1101

    is_eq = stripped_pred == target.cpu()
    seq_acc = 100 * is_eq.all(axis=1).float().mean()
    token_acc = 100 * is_eq.float().mean()

    return seq_acc, token_acc


def seq2seq_sequence_accuracy(
        output: Tensor,
        target: Tensor,
        pad_idx: int,
        ) -> tuple[Tensor, Tensor]:
    """
    Calculate the sequence and token accuracies of a seq2seq-style output and
    target. In both calculations, all indexes of `target` that correspong to
    padding are omitted from the calculations. Note that the token accuracy
    weighs longer sequences higher (proportional to length). However, as this
    function is likely called on batches (rather than entire data set), this
    will only be true in a batch-wise sense and the final token accuracy will
    weigh observations proportional to their length within batches but
    uniformly across batches.

    Parameters
    ----------
    output : Tensor
        [B, SeqLen, Features]-shaped model output.
    target : Tensor
        [B, SeqLen]-shaped targets.
    pad_idx : int
        Which index used to represent padding.

    Returns
    -------
    (Tensor, Tensor)
        1-element tensors with the sequence and tokan accuracy, respectively.

    """
    max_index = torch.argmax(output, dim=2).detach().cpu() # pylint: disable=E1101
    _target = target.clone() # To allow in-place operations to not change input

    # Padded elements should not be accounted for in calculation; set to -1 to
    # ensure they match, allowing the calculation of sequence accuracy used
    target_padding_mask = (_target == pad_idx)
    max_index[target_padding_mask] = -1
    _target[target_padding_mask] = -1

    is_eq = max_index == _target.detach().cpu()
    seq_acc = 100 * is_eq.all(axis=1).float().mean()

    # When calculating token accuracy, make sure not to inflate with the padded
    # values; hence remove those from both numerator and enumerator
    token_acc = 100 * (is_eq.float().sum() - target_padding_mask.sum()) / (~target_padding_mask).sum()

    return seq_acc, token_acc


class CTCSeqAcc: # pylint: disable=C0115, R0903
    def __init__(self, blank_label: int):
        self.blank_label = blank_label

    def __call__(self, output, target):
        return ctc_sequence_accuracy(output, target, self.blank_label)


class Seq2SeqAccuracy: # pylint: disable=C0115, R0903
    def __init__(self, pad_idx: int):
        self.pad_idx = pad_idx

    def __call__(self, output, target):
        return seq2seq_sequence_accuracy(output, target, self.pad_idx)
