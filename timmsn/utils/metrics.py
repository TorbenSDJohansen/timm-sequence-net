# -*- coding: utf-8 -*-
"""
Created on Thu Sep  2 18:00:36 2021

@author: sa-tsdj
"""


import torch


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
