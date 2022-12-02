# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


import string

from typing import Union, List
from functools import partial

import numpy as np

from timmsn.data.formatters.registry import register_formatter

from .constants import UNK_IDX, PAD_IDX, BOS_IDX, EOS_IDX, SEP_IDX


# TODO make alphanumeric seq perhaps, with subcases for only letters, numbers

ALLOWED_SEPS = {' ', '-', ':', '/', '.'}
ALLOWED_MISSING = {'0=Mangler', ''}

SEP_VALUE = ' '
EMPTY_VALUE = '0=Mangler'
UNK_VALUE = '?'
INVALID_PRED_VALUE = 'InvalidPred'

def _construct_maps():
    letters = sorted(string.ascii_lowercase) + ['æ', 'ø', 'å']
    assert len(letters) == len(set(letters))

    offset = SEP_IDX + 1
    map_letter_idx = {letter: idx + offset for idx, letter in enumerate(letters)}
    map_idx_letter = {v: k for k, v in map_letter_idx.items()}

    return map_letter_idx, map_idx_letter


MAP_LETTER_IDX, MAP_IDX_LETTER = _construct_maps()

def _cast_seps(seq: str) -> str:
    for sep in ALLOWED_SEPS:
        seq = seq.replace(sep, SEP_VALUE)

    return seq


def _sanitize(raw_input: str) -> Union[None, str]:
    if raw_input is None:
        return None

    if not isinstance(raw_input, str):
        raise Exception(
            f'Raw input must be string or None, received input {raw_input}' +
            f' of type {type(raw_input)}.'
            )

    return _cast_seps(raw_input).strip(SEP_VALUE)


def _format_word(word: str) -> List[int]:
    if word in ALLOWED_MISSING:
        return []

    label = []

    for char in word:
        label.append(MAP_LETTER_IDX.get(char, UNK_IDX))

    return label


def _clean_word(word: np.ndarray) -> str:
    return ''.join([MAP_IDX_LETTER.get(x, UNK_VALUE) for x in word])


def _format_seq(
        raw_seq: str,
        max_seq_len: int,
        ) -> np.ndarray:
    assert len(raw_seq) <= max_seq_len, (raw_seq, max_seq_len)

    seq = raw_seq.split(SEP_VALUE)
    words = [BOS_IDX]

    for word in seq:
        words.extend(_format_word(word.lower()))
        words.append(SEP_IDX)

    # Right now there is an SEP_IDX after last word, replace with EOS_IDX
    words[-1] = EOS_IDX

    # Now pad to uniform length (+ 2 due to BOS and EOS)
    padding = max_seq_len + 2 - len(words)
    words.extend([PAD_IDX] * padding)

    label = np.array(words)

    clean = _clean_seq(label, max_seq_len, False)

    if SEP_VALUE.join(seq) != clean and not raw_seq == INVALID_PRED_VALUE:
        raise Exception(seq, label, clean)

    return label.astype('float') # length `max_seq_len + 2`


def _clean_seq(
        raw_pred: np.ndarray,
        max_seq_len: int,
        assert_consistency: bool = True
        ) -> str:
    _max_seq_len = max_seq_len + 2 # to account for BOS and EOS

    if len(raw_pred) > _max_seq_len:
        mod_pred = raw_pred[:_max_seq_len]
    elif len(raw_pred) < _max_seq_len:
        mod_pred = np.concatenate([raw_pred, np.array([PAD_IDX] * (_max_seq_len - len(raw_pred)))])
    else:
        mod_pred = raw_pred

    # No longer trivial to map back, what if multiple BOS or EOS, or BOS placed
    # after EOS. Currently strong requirements of one of each and correct order
    is_bos = mod_pred == BOS_IDX
    is_eos = mod_pred == EOS_IDX

    if is_bos.sum() == 1 and is_eos.sum() == 1 and np.argmax(is_bos) < np.argmax(is_eos):
        mod_pred = mod_pred[np.argmax(is_bos):np.argmax(is_eos)]

        start_idx = 1
        words = []

        for idx_sep in np.where(mod_pred == SEP_IDX)[0]:
            words.append(_clean_word(mod_pred[start_idx:idx_sep]))
            start_idx = idx_sep + 1

        words.append(_clean_word(mod_pred[start_idx:]))
    else:
        words = [INVALID_PRED_VALUE]

    clean = SEP_VALUE.join(words)

    if assert_consistency:
        transformed_clean = _format_seq(clean, max_seq_len)
        transformed_clean = transformed_clean[:np.argmax(transformed_clean == EOS_IDX)]

        if clean != INVALID_PRED_VALUE and not all(mod_pred.astype('float') == transformed_clean):
            raise Exception(raw_pred, mod_pred, clean, transformed_clean)

    return clean


def _grab_subseq(seq: str, start: int, end: Union[int, None]) -> str:
    split = seq.split(SEP_VALUE)
    sub = split[start:end]
    seq = SEP_VALUE.join(sub)

    return seq


class LetterSeqFormatter(): # pylint: disable=C0115, R0903
    """
    Formatter for any continous subsequence of a sequence of words of letters,
    specifically lowercase a-å. For example, this can be used to grab the last
    name from a full name, used to grab the first N words in a list of words,
    or used to grab all words in a sequence of words.

    Parameters
    ----------
    max_seq_len : int
        Maximum length of sub-sequence; all shorter sequences are padded to
        this length + 2, as a BOS and an EOS sumbol are inserted.
    start : int
        Which word to start from (counting from 0).
    end : Union[int, None]
        Which word to end at; use None to continue to (and with) the last word.

    """
    def __init__(self, max_seq_len: int, start: int, end: Union[int, None]):
        self._max_seq_len = max_seq_len
        self.grab_subseq = partial(_grab_subseq, start=start, end=end)

    @property
    def max_seq_len(self):
        print(f'Max. seq. len.: {self._max_seq_len} + 2, since BOS and EOS token.')
        return self._max_seq_len + 2

    @property
    def num_classes(self):
        return [max(MAP_IDX_LETTER) + 1] * (self._max_seq_len + 2) # + 2 for BOS, EOS

    def transform_label(self, raw_input: str) -> np.ndarray:
        seq = _sanitize(raw_input)

        if seq is None:
            return None

        seq = self.grab_subseq(raw_input)

        return _format_seq(seq, self._max_seq_len)

    def clean_pred(self, raw_pred: np.ndarray, assert_consistency: bool = True) -> Union[str, None]:
        return _clean_seq(raw_pred, self._max_seq_len, assert_consistency)


@register_formatter
def lastword() -> LetterSeqFormatter:
    return LetterSeqFormatter(18, -1, None)


@register_formatter
def firstword() -> LetterSeqFormatter:
    return LetterSeqFormatter(18, 0, 1)


@register_formatter
def allwords() -> LetterSeqFormatter:
    return LetterSeqFormatter(100, 0, None)
