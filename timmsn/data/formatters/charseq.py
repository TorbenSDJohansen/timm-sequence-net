# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

Formatter on space of letters and numbers, subsets of these, and some generali-
zations.

"""


import string

from functools import partial
from typing import Union, List, Set, Dict, Tuple, Callable

import numpy as np

from .registry import register_formatter
from .constants import UNK_IDX, PAD_IDX, BOS_IDX, EOS_IDX, SEP_IDX


__all__ = [
    'CharSeqFormatter',
    'CharSeqFormatterAnyLength',
    'CharSeqSepFormatter',
    'CharSeqSepSubsetFormatter',
    ]

def construct_map(chars: List[str]) -> Tuple[Dict[str, int], Dict[int, str]]:
    for char in chars:
        if not isinstance(char, str):
            raise ValueError(f'char-idx map keys must be str, got {char} from {chars}')

    if not len(chars) == len(set(chars)):
        raise ValueError(f'chars contain duplicate elements {chars}')

    offset = SEP_IDX + 1
    map_char_idx = {char: idx + offset for idx, char in enumerate(chars)}
    map_idx_char = {v: k for k, v in map_char_idx.items()}

    return map_char_idx, map_idx_char


def construct_ascii_lowercase_map() -> Tuple[Dict[str, int], Dict[int, str]]:
    chars = list(string.ascii_lowercase) + ['æ', 'ø', 'å']

    return construct_map(chars)


def construct_base_char_idx_map() -> Tuple[Dict[str, int], Dict[int, str]]:
    chars = list(string.ascii_lowercase) + ['æ', 'ø', 'å']
    chars += [str(x) for x in range(10)]

    return construct_map(chars)


def format_seq(
        raw_seq: str,
        max_seq_len: int,
        sep_value: Union[str, None],
        invalid_pred_value: str,
        format_chunk: Callable,
        clean_chunk: Callable,
        target_max_seq_len: bool = False,
        ) -> np.ndarray:
    if target_max_seq_len: # keep at most the first `max_seq_len` tokens
        raw_seq = raw_seq[:max_seq_len]
    elif len(raw_seq) > max_seq_len:
        raise ValueError(f'Input seq. longer than max. seq. len.: {len(raw_seq)} > {max_seq_len}')

    if sep_value is None:
        seq = [raw_seq]
    else:
        seq = raw_seq.split(sep_value)

    label = [BOS_IDX]

    for chunk in seq:
        label.extend(format_chunk(chunk))
        label.append(SEP_IDX)

    # Right now there is an SEP_IDX after last word, replace with EOS_IDX
    label[-1] = EOS_IDX

    # Now pad to uniform length (+ 2 due to BOS and EOS)
    padding = max_seq_len + 2 - len(label)
    label.extend([PAD_IDX] * padding)

    label = np.array(label)

    clean = clean_seq(
        raw_pred=label,
        max_seq_len=max_seq_len,
        sep_value=sep_value,
        invalid_pred_value=invalid_pred_value,
        format_chunk=format_chunk,
        clean_chunk=clean_chunk,
        assert_consistency=False, # To avoid infinite recursion
        )

    if raw_seq not in {clean, invalid_pred_value}:
        raise ValueError(raw_seq, seq, label, clean)

    return label.astype('float') # length `max_seq_len + 2`


def clean_seq(
        raw_pred: np.ndarray,
        max_seq_len: int,
        sep_value: Union[str, None],
        invalid_pred_value: str,
        format_chunk: Callable,
        clean_chunk: Callable,
        assert_consistency: bool = True,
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
        chunks = []

        for idx_sep in np.where(mod_pred == SEP_IDX)[0]:
            chunks.append(clean_chunk(mod_pred[start_idx:idx_sep]))
            start_idx = idx_sep + 1

        chunks.append(clean_chunk(mod_pred[start_idx:]))
    else:
        chunks = [invalid_pred_value]

    if sep_value is None:
        # ''.join(chunks) instead of chunks[0] as there in principle could be
        # multiple parts as network could predict SEP_IDX
        clean = ''.join(chunks)
    else:
        clean = sep_value.join(chunks)

    if assert_consistency:
        transformed_clean = format_seq(
            raw_seq=clean,
            max_seq_len=max_seq_len,
            sep_value=sep_value,
            invalid_pred_value=invalid_pred_value,
            format_chunk=format_chunk,
            clean_chunk=clean_chunk,
            )
        transformed_clean = transformed_clean[:np.argmax(transformed_clean == EOS_IDX)]

        if clean != invalid_pred_value and not all(mod_pred.astype('float') == transformed_clean):
            raise ValueError(raw_pred, mod_pred, clean, transformed_clean)

    return clean


class CharSeqFormatter:
    # Pre-initialization declaration to show guaranteed attribute existence
    format_seq = None
    clean_seq = None

    def __init__(
            self,
            max_seq_len: int,
            map_char_idx: Dict[str, int],
            map_idx_char: Dict[int, str],
            allowed_empty: Set[str],
            empty_value: str,
            unk_value: str,
            invalid_pred_value: str = 'InvalidPred',
            ):
        self._max_seq_len = max_seq_len
        self.map_char_idx = map_char_idx
        self.map_idx_char = map_idx_char
        self.allowed_empty = allowed_empty
        self.empty_value = empty_value
        self.unk_value = unk_value
        self.invalid_pred_value = invalid_pred_value

        self._check_input()
        self.initialize(max_seq_len=self._max_seq_len)

        # NOTE: will fail if any char not in map_char_idx; while these are
        # correctly mapped to UNK_IDX and also back to "?", the cycle
        # consistenty check will fail

        # TODO Consider add check_input method always called, can then be
        # extended by subclasses

    def _check_input(self):
        if not isinstance(self._max_seq_len, int):
            raise TypeError(f'Maximum seq. len. must be int, got {self._max_seq_len}')

        if self._max_seq_len < 1:
            raise ValueError(f'Seq. len. without BOS and EOS must be at least 1, got {self._max_seq_len}')

        if not isinstance(self.allowed_empty, set):
            raise TypeError(f'allowed_empty must be a set, got {self.allowed_empty} of type {type(self.allowed_empty)}')

        for empty in self.allowed_empty:
            if not isinstance(empty, str):
                raise TypeError(f'empty vals must be type str, got {empty}')

        if not isinstance(self.map_char_idx, dict):
            raise TypeError(f'map_char_idx must be dict, got {self.map_char_idx}')

        if not isinstance(self.map_idx_char, dict):
            raise TypeError(f'map_idx_char must be dict, got {self.map_idx_char}')

        if not self.map_char_idx == {v: k for k, v in self.map_idx_char.items()}:
            raise ValueError(f'map_char_idx {self.map_char_idx} must match map_idx_char {self.map_char_idx}')

        for key in self.map_char_idx.keys():
            if len(key) != 1:
                raise ValueError(f'map_char_idx keys must be single characters, got key {key}')

        for key in self.map_idx_char.keys():
            if key in {UNK_IDX, PAD_IDX, BOS_IDX, EOS_IDX, SEP_IDX}:
                raise ValueError(f'map_idx_char keys not allowed to match any default idxs, got {self.map_idx_char}')

            if key < 0:
                raise ValueError(f'map_idx_char keys cannot be negative, got {self.map_idx_char} with key {key}')

        if len(self.map_idx_char) != (max(self.map_idx_char) - min(self.map_idx_char) + 1):
            raise ValueError(f'Indexes must follow x, x + 1, ..., x + k, got {sorted(self.map_idx_char)}')

    def initialize(self, max_seq_len: int):
        self.format_seq = partial(
            format_seq,
            max_seq_len=max_seq_len,
            sep_value=None,
            invalid_pred_value=self.invalid_pred_value,
            format_chunk=self.format_chunk,
            clean_chunk=self.clean_chunk,
            )
        self.clean_seq = partial(
            clean_seq,
            max_seq_len=max_seq_len,
            sep_value=None,
            invalid_pred_value=self.invalid_pred_value,
            format_chunk=self.format_chunk,
            clean_chunk=self.clean_chunk,
            )

    def sanitize(self, raw_input) -> Union[None, str]:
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

    def format_chunk(self, chunk: str) -> List[int]:
        if chunk in self.allowed_empty:
            return []

        label = []

        for char in chunk:
            label.append(self.map_char_idx.get(char, UNK_IDX))

        return label

    def clean_chunk(self, chunk: np.ndarray) -> str:
        return ''.join([self.map_idx_char.get(x, self.unk_value) for x in chunk])

    @property
    def max_seq_len(self):
        print(f'Max. seq. len.: {self._max_seq_len} + 2, since BOS and EOS token.')
        return self._max_seq_len + 2

    @property
    def num_classes(self):
        return [max(self.map_idx_char) + 1] * (self._max_seq_len + 2) # + 2 for BOS, EOS

    def transform_label(self, raw_input: str) -> np.ndarray: # output: array of non-negative "ints"; represented as floats
        seq = self.sanitize(raw_input)

        if seq is None:
            return None

        return self.format_seq(seq)

    def clean_pred(self, raw_pred: np.ndarray, assert_consistency: bool = True) -> Union[str, None]: # input: array of non-negative ints
        clean = self.clean_seq(raw_pred, assert_consistency=assert_consistency)

        if clean == '':
            clean = self.empty_value # cast empty to desired value

        return clean


class CharSeqFormatterAnyLength(CharSeqFormatter):
    ''' Subclass CharSeqFormatter with the sole purpose of shortening input
    sequences to `max_seq_len` by slicing up to `max_seq_len` instead of
    raising ValueError. This is useful to create "any input"-like formatters.

    '''
    def initialize(self, max_seq_len: int):
        self.format_seq = partial(
            format_seq,
            max_seq_len=max_seq_len,
            sep_value=None,
            invalid_pred_value=self.invalid_pred_value,
            format_chunk=self.format_chunk,
            clean_chunk=self.clean_chunk,
            target_max_seq_len=True,
            )
        self.clean_seq = partial(
            clean_seq,
            max_seq_len=max_seq_len,
            sep_value=None,
            invalid_pred_value=self.invalid_pred_value,
            format_chunk=self.format_chunk,
            clean_chunk=self.clean_chunk,
            )


class CharSeqSepFormatter(CharSeqFormatter):
    def __init__(self, allowed_seps: Set[str], sep_value: str, *args, **kwargs):
        self.allowed_seps = allowed_seps
        self.sep_value = sep_value

        # On purpose placement *after* child attributes definition, as new
        # `self.initialization` requires `self.sep_value` to be set
        super().__init__(*args, **kwargs)

        self._check_child_input()

    def _check_child_input(self):
        if not isinstance(self.allowed_seps, set):
            raise TypeError(f'allowed_seps must be a set, got {self.allowed_seps} of type {type(self.allowed_seps)}')

        for sep in self.allowed_seps:
            if not isinstance(sep, str):
                raise TypeError(f'seperators must be type str, got {sep}')

    def initialize(self, max_seq_len: int):
        self.format_seq = partial(
            format_seq,
            max_seq_len=self._max_seq_len,
            sep_value=self.sep_value,
            invalid_pred_value=self.invalid_pred_value,
            format_chunk=self.format_chunk,
            clean_chunk=self.clean_chunk,
            )
        self.clean_seq = partial(
            clean_seq,
            max_seq_len=self._max_seq_len,
            sep_value=self.sep_value,
            invalid_pred_value=self.invalid_pred_value,
            format_chunk=self.format_chunk,
            clean_chunk=self.clean_chunk,
            )

    def cast_seps(self, seq: str) -> str:
        for sep in self.allowed_seps:
            seq = seq.replace(sep, self.sep_value)

        return seq

    def sanitize(self, raw_input) -> Union[None, str]:
        raw_input = super().sanitize(raw_input)

        if raw_input is None:
            return None

        return self.cast_seps(raw_input).strip(self.sep_value)


class CharSeqSepSubsetFormatter(CharSeqSepFormatter):
    def __init__(self, start: int, end: Union[int, None], *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.start = start
        self.end = end

    def grab_subseq(self, seq: str) -> str:
        split = seq.split(self.sep_value)
        sub = split[self.start:self.end]
        seq = self.sep_value.join(sub)

        return seq

    def sanitize(self, raw_input) -> Union[None, str]:
        raw_input = super().sanitize(raw_input)

        if raw_input is None:
            return None

        return self.grab_subseq(raw_input)


@register_formatter
def alphanum_2() -> CharSeqFormatter:
    map_char_idx, map_idx_char = construct_base_char_idx_map()

    formatter = CharSeqFormatter(
        max_seq_len=2, # this is before BOS and EOS tokens added
        map_char_idx=map_char_idx,
        map_idx_char=map_idx_char,
        allowed_empty={'', '0=Mangler'},
        empty_value='',
        unk_value='?',
        invalid_pred_value='InvalidPred',
        )

    return formatter


@register_formatter
def anyascii() -> CharSeqFormatterAnyLength:
    chars = string.printable
    chars += 'æøåÆØÅ'
    map_char_idx, map_idx_char = construct_map(chars)

    formatter = CharSeqFormatterAnyLength(
        max_seq_len=40, # this is before BOS and EOS tokens added
        map_char_idx=map_char_idx,
        map_idx_char=map_idx_char,
        allowed_empty={'', '0=Mangler'},
        empty_value='',
        unk_value='<unk>', # Does not make sense to use "?" here, as it is a valid token
        invalid_pred_value='InvalidPred',
        )

    return formatter
