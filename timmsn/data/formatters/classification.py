# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

Formatter for classification, i.e., 1-element sequence.

"""


from typing import Dict, List, Set, Tuple, Union

import numpy as np

from .abstract_formatter import AbstractFormatter
from .registry import register_formatter_with_prefix
from .constants import UNK_IDX, PAD_IDX, BOS_IDX, EOS_IDX, SEP_IDX


__all__ = ['ClassificationFormatter']

def construct_classification_map(classes: List[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    for some_class in classes:
        if not isinstance(some_class, str):
            raise ValueError(f'class-idx map keys must be str, got {some_class} from {classes}')

    if not len(classes) == len(set(classes)):
        raise ValueError(f'classes contain duplicate elements {classes}')

    offset = SEP_IDX + 1
    map_class_idx = {_class: idx + offset for idx, _class in enumerate(classes)}
    map_idx_class = {v: k for k, v in map_class_idx.items()}

    return map_class_idx, map_idx_class


class ClassificationFormatter(AbstractFormatter):
    def __init__(
            self,
            map_class_idx: Dict[str, int],
            map_idx_class: Dict[int, str],
            allowed_empty: Set[str],
            empty_value: str,
            unk_value: str,
            invalid_pred_value: str = 'InvalidPred',
            ):
        self.map_class_idx = map_class_idx
        self.map_idx_class = map_idx_class
        self.allowed_empty = allowed_empty
        self.empty_value = empty_value
        self.unk_value = unk_value
        self.invalid_pred_value = invalid_pred_value

        self._max_seq_len = 1

        self._check_input()

    def _check_input(self):
        if self.unk_value in ['', *self.map_class_idx.keys()]:
            raise ValueError(f'unk_value ({self.unk_value}) cannot be empty str or key in map_class_idx')

        if not isinstance(self.allowed_empty, set):
            raise TypeError(f'allowed_empty must be a set, got {self.allowed_empty} of type {type(self.allowed_empty)}')

        for empty in self.allowed_empty:
            if not isinstance(empty, str):
                raise TypeError(f'empty vals must be type str, got {empty}')

        if not isinstance(self.map_class_idx, dict):
            raise TypeError(f'map_class_idx must be dict, got {self.map_class_idx}')

        if not isinstance(self.map_idx_class, dict):
            raise TypeError(f'map_idx_class must be dict, got {self.map_idx_class}')

        if not self.map_class_idx == {v: k for k, v in self.map_idx_class.items()}:
            raise ValueError(f'map_class_idx {self.map_class_idx} must match map_idx_class {self.map_idx_class}')

        for key in self.map_class_idx.keys():
            if key == '':
                raise ValueError(f'class ({key}) cannot be empty str')

            if not isinstance(key, str):
                raise TypeError(f'classes must be type str, got {key} of type {type(key)}')

        for key in self.map_idx_class.keys():
            if key in {UNK_IDX, PAD_IDX, BOS_IDX, EOS_IDX, SEP_IDX}:
                raise ValueError(f'map_idx_class keys not allowed to match any default idxs, got {self.map_idx_class}')

            if key < 0:
                raise ValueError(f'map_idx_class keys cannot be negative, got {self.map_idx_class} with key {key}')

        if len(self.map_idx_class) != (max(self.map_idx_class) - min(self.map_idx_class) + 1):
            raise ValueError(f'Indexes must follow x, x + 1, ..., x + k, got {sorted(self.map_idx_class)}')

    def autogen(self):
        raise NotImplementedError

    def sanitize(self, raw_input: Union[str, int, None]) -> Union[None, str]:
        if raw_input is None:
            return None

        if isinstance(raw_input, int):
            raw_input = str(raw_input)

        if not isinstance(raw_input, str):
            raise TypeError(
                f'Raw input must be string, int, or None, received input {raw_input}' +
                f' of type {type(raw_input)}.'
                )

        if raw_input in self.allowed_empty:
            raw_input = '' # internally always handle empty as ''

        return raw_input

    @property
    def max_seq_len(self):
        print('Max. seq. len. is 3 rather than 1 due to BOS and EOS tokens')
        return self._max_seq_len + 2

    @property
    def num_classes(self):
        return [max(self.map_idx_class) + 1] * (self._max_seq_len + 2)

    def transform_label(self, raw_input: str) -> np.ndarray: # output: array of non-negative "ints"; represented as floats
        raw_input = self.sanitize(raw_input)

        if raw_input is None:
            return None

        if raw_input == '':
            label = np.array([BOS_IDX, EOS_IDX, PAD_IDX])
        else:
            label = self.map_class_idx.get(raw_input, UNK_IDX)
            label = np.array([BOS_IDX, label, EOS_IDX])

        clean = self.clean_pred(label, assert_consistency=False)

        if clean not in (raw_input, self.unk_value):
            raise ValueError(f'{raw_input} must match {clean}')

        return label.astype('float')

    def clean_pred(self, raw_pred: np.ndarray, assert_consistency: bool = True) -> Union[str, None]: # input: array of non-negative ints
        # valid preds always of form [BOS, X, EOS] or [BOS, EOS, PAD_IDX]
        # -> drop last element if it is PAD_IDX before moving on
        if raw_pred[-1] == PAD_IDX:
            mod_pred = raw_pred[:-1]
        else:
            mod_pred = raw_pred

        if not len(mod_pred) in (2, 3): # must be 2 if empty and otherwise 3
            clean = self.invalid_pred_value
        if mod_pred[0] != BOS_IDX or mod_pred[-1] != EOS_IDX:
            clean = self.invalid_pred_value

        if len(mod_pred) == 2:
            clean = self.empty_value # cast empty to desired value
        elif mod_pred[1] == UNK_IDX:
            clean = self.unk_value
        else: # here if raw pred is [BOS_IDX, X, EOS_IDX] and X is not UNK_IDX
            clean = self.map_idx_class.get(mod_pred[1], self.invalid_pred_value)

        if assert_consistency:
            transformed_clean = self.transform_label(clean)

            if clean != self.invalid_pred_value and not (raw_pred.astype('float') == transformed_clean).all():
                raise ValueError(raw_pred, mod_pred, clean, transformed_clean)

        return clean


@register_formatter_with_prefix('example')
def city_classifier() -> ClassificationFormatter:
    ''' To create formatter for some other classification task, simply change
    the classes below to a list of classes for your specific task.

    '''
    classes = [
        'Odense',
        'Vejle',
        'Kolding',
        'København',
        'Århus',
        'Aalborg',
        ]
    map_class_idx, map_idx_class = construct_classification_map(classes)

    formatter = ClassificationFormatter(
        map_class_idx=map_class_idx,
        map_idx_class=map_idx_class,
        allowed_empty={'', '0=Mangler'},
        empty_value='',
        unk_value='?'
        )

    return formatter


@register_formatter_with_prefix('example')
def two_digits_classifier() -> ClassificationFormatter:
    ''' Example of casting 2-digit problem as classification problem.

    '''
    classes = [str(x) for x in range(100)]
    map_class_idx, map_idx_class = construct_classification_map(classes)

    formatter = ClassificationFormatter(
        map_class_idx=map_class_idx,
        map_idx_class=map_idx_class,
        allowed_empty={'', '0=Mangler'},
        empty_value='',
        unk_value='?'
        )

    return formatter
