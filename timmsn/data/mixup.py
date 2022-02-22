# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

Mixup and Cutmix, where target/label is a sequence. Implementation subclasses
from timm.

Code Reference:
Pytorch Image Model: https://github.com/rwightman/pytorch-image-models
"""


import torch

from timm.data.mixup import mixup_target as timm_mixup_target
from timm.data import Mixup as TimmMixup
from timm.data import FastCollateMixup as TimmFastCollateMixup


def mixup_target(
        target: torch.Tensor,
        num_classes: list,
        lam: float = 1.0,
        smoothing: float = 0.0,
        device: str or torch.device = 'cuda', # pylint: disable=E1101
        ) -> torch.Tensor:
    """
    Apply mixup (and/or cutmix) to labels.

    Parameters
    ----------
    target : torch.Tensor
        [BATCH_SIZE, len(sum_classes)]-shape Tensor of targets (ints).
    num_classes : List[int]
        List of number of classes for each element in sequence.
    lam : float, optional
        Lambda value. The default is 1.0.
    smoothing : float, optional
        Label smoothing. The default is 0.0.
    device : str or torch.device, optional
        Device to store tensor on. The default is 'cuda'.

    Returns
    -------
    torch.Tensor
        [BATCH_SIZE, sum(num_classes)]-shape Tensor of targets (floats).

    """
    # Possible to pass in list of smoothing(s), if wanted... probably not

    new_target = []

    for i, _num_classes in enumerate(num_classes):
        new_target.append(timm_mixup_target(target[:, i], _num_classes, lam, smoothing, device))

    return torch.cat(new_target, axis=1) # pylint: disable=E1101


class Mixup(TimmMixup): # pylint:disable=R0903
    '''
    Extend timm Mixup impl. to setting where target is a sequence, and apply
    target mixing separately for each element in sequence.

    Parameters
    ----------
    mixup_alpha : float, optional
        mixup alpha value, mixup is active if > 0.
    cutmix_alpha : float, optional
        cutmix alpha value, cutmix is active if > 0.
    cutmix_minmax : List[float], optional
        cutmix min/max image ratio, cutmix is active and uses this vs alpha if
        not None.
    prob : float, optional
        probability of applying mixup or cutmix per batch or element
    switch_prob : float, optional
        probability of switching to cutmix instead of mixup when both are
        active
    mode : str, optional
        how to apply mixup/cutmix params (per 'batch', 'pair' (pair of
        elements), 'elem' (element)
    correct_lam : bool, optional
        apply lambda correction when cutmix bbox clipped by image borders
    label_smoothing : float, optional
        apply label smoothing to the mixed target tensor
    num_classes : List[int], optional
        number of classes for target

    Returns (of __call__)
    -------
    x : torch.Tensor
        Batch of images after mixup/cutmix is applied.
    target : torch.Tensor
        Batch of targets after `mixup_target` is applied.

    '''
    def __call__(self, x, target):
        assert len(x) % 2 == 0, 'Batch size should be even when using this'
        assert target.shape[1] == len(self.num_classes), 'Seq. len. must match'

        if self.mode == 'elem':
            lam = self._mix_elem(x)
        elif self.mode == 'pair':
            lam = self._mix_pair(x)
        else:
            lam = self._mix_batch(x)

        target = mixup_target(target, self.num_classes, lam, self.label_smoothing, x.device)

        return x, target


class FastCollateMixup(TimmFastCollateMixup): # pylint:disable=R0903
    '''
    Extend timm Mixup impl. to setting where target is a sequence, and apply
    target mixing separately for each element in sequence.

    Parameters
    ----------
    mixup_alpha : float, optional
        mixup alpha value, mixup is active if > 0.
    cutmix_alpha : float, optional
        cutmix alpha value, cutmix is active if > 0.
    cutmix_minmax : List[float], optional
        cutmix min/max image ratio, cutmix is active and uses this vs alpha if
        not None.
    prob : float, optional
        probability of applying mixup or cutmix per batch or element
    switch_prob : float, optional
        probability of switching to cutmix instead of mixup when both are
        active
    mode : str, optional
        how to apply mixup/cutmix params (per 'batch', 'pair' (pair of
        elements), 'elem' (element)
    correct_lam : bool, optional
        apply lambda correction when cutmix bbox clipped by image borders
    label_smoothing : float, optional
        apply label smoothing to the mixed target tensor
    num_classes : List[int], optional
        number of classes for target

    Returns (of __call__)
    -------
    output : torch.Tensor
        Batch of images after mixup/cutmix is applied.
    target : torch.Tensor
        Batch of targets after `mixup_target` is applied.

    '''
    def __call__(self, batch, _=None):
        batch_size = len(batch)
        assert batch_size % 2 == 0, 'Batch size should be even when using this'
        # assert batch[1].shape[1] == len(self.num_classes), 'Seq. len. must match'

        half = 'half' in self.mode

        if half:
            batch_size //= 2

        output = torch.zeros((batch_size, *batch[0][0].shape), dtype=torch.uint8) # pylint: disable=E1101

        if self.mode == 'elem' or self.mode == 'half':
            lam = self._mix_elem_collate(output, batch, half=half)
        elif self.mode == 'pair':
            lam = self._mix_pair_collate(output, batch)
        else:
            lam = self._mix_batch_collate(output, batch)

        target = torch.tensor([b[1] for b in batch], dtype=torch.int64) # pylint: disable=E1101
        target = mixup_target(target, self.num_classes, lam, self.label_smoothing, device='cpu')
        target = target[:batch_size]

        return output, target
