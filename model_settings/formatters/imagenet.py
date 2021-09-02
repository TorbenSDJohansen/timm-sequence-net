# -*- coding: utf-8 -*-
"""
Created on Fri Aug 20 09:24:03 2021

@author: sa-tsdj
"""


import numpy as np


def clean_pred(raw_pred: np.ndarray, assert_consistency: bool = True) -> str:
    clean = str(int(raw_pred[0]))

    if assert_consistency:
        transformed_clean = transform_label(clean)

        if not (transformed_clean is None or all(raw_pred.astype('float') == transformed_clean)):
            raise Exception(raw_pred, clean, transformed_clean)

    return clean


def transform_label(raw_input: str) -> np.ndarray:
    assert isinstance(raw_input, str)

    mod_input = int(raw_input)

    assert 0 <= mod_input < 1000

    label = np.array([mod_input])

    # Assert consistency.
    if str(mod_input) != clean_pred(label, False):
        raise Exception(raw_input, mod_input, clean_pred(label, False))

    label = label.astype('float')

    return label
