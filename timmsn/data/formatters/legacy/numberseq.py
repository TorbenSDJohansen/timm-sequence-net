# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

Maps a sequence of numbers into a label (and back again).

Leading 0s are deleted, i.e., "0023" is treated as "23".

"""


import warnings

import numpy as np

from ..registry import register_legacy_formatter


__all__ = ['NumSeqFormatter']

def _sanitize(raw_input: str or int or float):
    if raw_input is None:
        return None

    if raw_input in ('b', 'bad cpd'):
        return None

    if isinstance(raw_input, float):
        assert int(raw_input) == raw_input, raw_input # assert no decimals

    raw_input = int(raw_input) # this also removes leading 0s from str
    raw_input = str(raw_input)

    return raw_input


class NumSeqFormatter: # pylint: disable=C0115
    def __init__(self, max_len: int, min_len: int = 1):
        warning_str = f'''
        Use of {__name__}.{self.__class__.__name__} formatter is no longer
        supported and may be removed in a future version.
        '''
        warning_str = ' '.join(warning_str.split('\n')).strip()
        warning_str = ' '.join(warning_str.split())
        warnings.warn(warning_str, DeprecationWarning)

        if not max_len >= min_len >= 1:
            raise ValueError('max_len >= min_len >= 1 not satisfied')

        self.max_len = max_len
        self.min_len = min_len
        self.num_classes = [11] * self.max_len

    def transform_label(self, raw_input: int or float or str) -> np.ndarray: # pylint: disable=C0116
        if raw_input == 'empty':
            return np.array([10] * self.max_len).astype('float')

        mod_input = _sanitize(raw_input)

        if mod_input is None:
            return mod_input

        assert self.max_len >= len(mod_input) >= self.min_len
        label = [10] * (self.max_len - len(mod_input))

        for digit in mod_input:
            label.append(int(digit))

        # Assert consistency.
        assert mod_input == str(self.clean_pred(label, False)), self.clean_pred(label, False)

        label = np.array(label).astype('float')

        return label

    def clean_pred(self, raw_pred: np.ndarray, assert_consistency: bool = True) -> int: # pylint: disable=C0116
        pred = raw_pred.copy()

        # Start by deleting leading 10s (i.e. no number) and 0s
        nb_delete = 0

        for val in pred[:-1]:
            if val in (0, 10):
                nb_delete += 1
            else:
                break

        if 10 in pred[nb_delete:]:
            # If any, assume the field is truly empty...
            return 'empty'

        pred[:nb_delete] = [10] * nb_delete

        clean = []

        for val in pred:
            if val == 10:
                continue
            clean.append(str(val))

        clean = int(''.join(clean))

        # Need to be cycle consistent - however, the function may be called from
        # `transform_label`, and we do not want infinite recursion, hence the if.
        if assert_consistency:
            transformed_clean = self.transform_label(clean)
            if not (transformed_clean is None or all(pred.astype('float') == transformed_clean)):
                raise ValueError(raw_pred, pred, clean, transformed_clean)

        return clean


@register_legacy_formatter
def numseq(**kwargs) -> NumSeqFormatter:
    return NumSeqFormatter(**kwargs)
