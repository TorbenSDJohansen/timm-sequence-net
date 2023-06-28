# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


import string
import warnings

import numpy as np

from ..registry import register_legacy_formatter


__all__ = ['NameFormatter']

def _construct_maps(rm_spaces: bool = True):
    assert isinstance(rm_spaces, bool)

    letters = list(string.ascii_lowercase)

    if not rm_spaces:
        letters += [' ']

    map_letter_idx = {letter: idx for idx, letter in enumerate(letters)}
    map_idx_letter = {v: k for k, v in map_letter_idx.items()}

    missing_indicator = max(map_idx_letter.keys()) + 1

    return map_letter_idx, map_idx_letter, missing_indicator


class NameFormatter(): # pylint: disable=C0115, R0903
    def __init__(
            self,
            label_format: str,
            max_name_len: int,
            max_nb_names: int,
            rm_spaces: bool = False,
            ):
        warning_str = f'''
        Use of {__name__}.{self.__class__.__name__} formatter is no longer
        supported and may be removed in a future version.
        '''
        warning_str = ' '.join(warning_str.split('\n')).strip()
        warning_str = ' '.join(warning_str.split())
        warnings.warn(warning_str, DeprecationWarning)

        self.map_format = {
            'last': (self.transform_label_individual_name, self.clean_pred_individual_name),
            # 'first': None,
            # 'full': None,
            }

        assert label_format in self.map_format.keys()
        assert isinstance(max_name_len, int) and max_name_len > 0
        assert isinstance(max_nb_names, int) and max_nb_names > 0
        assert isinstance(rm_spaces, bool)

        self.label_format = label_format
        self.max_name_len = max_name_len
        self.max_nb_names = max_nb_names
        self.rm_spaces = rm_spaces

        self.map_letter_idx, self.map_idx_letter, self.missing_indicator = _construct_maps(
            self.rm_spaces,
            )

        self.nb_chars_pr_element = len(self.map_idx_letter) + 1
        self.transform_label, self.clean_pred = self.map_format[label_format]

        self.num_classes = self.get_output_size()

    def __repr__(self):
        return self.__class__.__name__ + '(max_name_len={0}, max_nb_names={1}, nb_chars_pr_element={2}, label_format={3}, rm_spaces={4})'.format(
            self.max_name_len, self.max_nb_names, self.nb_chars_pr_element, self.label_format, self.rm_spaces,
            )

    def get_output_size(self):
        '''
        Returns required output size.

        '''
        return [self.nb_chars_pr_element] * self.max_name_len * self.max_nb_names


    def reorder_preds_individual_name(self, raw_pred: np.ndarray) -> np.ndarray:
        '''
        Reorders predictions to have all non-missings in front. Works on individual
        name, not to be called on multiple names such as "torben johansen". In such
        cases, all first on "torben", then on "johansen".

        '''
        non_missings = []

        for i, val in enumerate(raw_pred):
            if val != self.missing_indicator:
                non_missings.append(i)

        pred = np.concatenate([
            raw_pred[non_missings],
            np.ones(self.max_name_len - len(non_missings), dtype=int) * self.missing_indicator,
            ])

        return pred


    def transform_label_individual_name(self, raw_input: str) -> np.ndarray:
        '''
        Formats the name to array of floats representing characters. The floats are
        just integers cast to float, as that format is used for training the neural
        networks.

        '''

        assert isinstance(raw_input, str)

        if self.rm_spaces:
            raw_input = raw_input.replace(' ', '')

        name_len = len(raw_input)

        assert self.max_name_len >= name_len

        label = []

        for char in raw_input:
            label.append(self.map_letter_idx[char])

        label += (self.max_name_len - name_len) * [self.missing_indicator]

        label = np.array(label)

        # Assert cycle consistency
        assert raw_input == self.clean_pred_individual_name(label, False)

        label = label.astype('float')

        return label


    def clean_pred_individual_name(
            self, raw_pred: np.ndarray, assert_consistency: bool = True
        ) -> str:
        '''
        Maps predictions back from integer to string representation.

        '''
        pred = self.reorder_preds_individual_name(raw_pred)

        clean = []

        for idx in pred:
            if idx == self.missing_indicator:
                continue
            clean.append(self.map_idx_letter[idx])

        clean = ''.join((clean))

        # Need to be cycle consistent - however, the function may be called from
        # `transform_label*`, and we do not want infinite recursion, hence the if.
        if assert_consistency:
            transformed_clean = self.transform_label_individual_name(clean)

            if not all(pred.astype('float') == transformed_clean):
                raise ValueError(raw_pred, pred, clean, transformed_clean)

        return clean


def names(**kwargs) -> NameFormatter:
    return NameFormatter(**kwargs)


@register_legacy_formatter
def lastnames(max_name_len: int, rm_spaces: bool) -> NameFormatter:
    return names(
        label_format='last',
        max_name_len=max_name_len,
        max_nb_names=1,
        rm_spaces=rm_spaces,
        )
