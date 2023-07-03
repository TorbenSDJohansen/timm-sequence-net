# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

"""


import warnings

import numpy as np

from ..registry import register_legacy_formatter
from ..constants import PAD_IDX, BOS_IDX, EOS_IDX, SEP_IDX


__all__ = ['Seq2SeqDateFormatter']

ALLOWED_SEPS = {' ', '-', ':', '/', '.'}
ALLOWED_MISSING = {','}

# The days and months are left-stripped for 0, meaning that "01" is still
# covered by the following.

ALLOWED_DAYS = {str(x) for x in range(1, 32)}
ALLOWED_DAYS = ALLOWED_DAYS.union(ALLOWED_MISSING)

ALLOWED_MONTHS = {str(x) for x in range(1, 13)}
ALLOWED_MONTHS = ALLOWED_MONTHS.union(ALLOWED_MISSING)

ALLOWED_YEARS = {str(x) for x in range(0, 3000)}
ALLOWED_YEARS = ALLOWED_YEARS.union({f'0{x}' for x in range(0, 10)})
ALLOWED_YEARS = ALLOWED_YEARS.union({f'00{x}' for x in range(0, 10)})
ALLOWED_YEARS = ALLOWED_YEARS.union({f'000{x}' for x in range(0, 10)})
ALLOWED_YEARS = ALLOWED_YEARS.union({f'0{x}' for x in range(10, 100)})
ALLOWED_YEARS = ALLOWED_YEARS.union({f'00{x}' for x in range(10, 100)})
ALLOWED_YEARS = ALLOWED_YEARS.union({f'0{x}' for x in range(100, 1000)})
ALLOWED_YEARS = ALLOWED_YEARS.union(ALLOWED_MISSING)

DIGIT_OFFSET = SEP_IDX + 1 # Map 0 -> 5, 1 -> 6, etc. for digits in date
MONTH_OFFSET = DIGIT_OFFSET + 10 # Additional offset for months

MAP_DIGITS = {i: i + DIGIT_OFFSET for i in range(10)}
MAP_MONTHS = {i: i + MONTH_OFFSET for i in range(1, 13)}

def _cast_seps(date: str):
    for sep in ALLOWED_SEPS:
        date = date.replace(sep, ':')

    return date


def _sanitize(raw_input: str):
    if raw_input is None:
        return None

    if not isinstance(raw_input, str):
        raise TypeError(
            f'Raw input must be string or None, received input {raw_input}' +
            f' of type {type(raw_input)}.'
            )

    if raw_input in ('b', 'bad cpd'):
        return None

    return _cast_seps(raw_input)


def _format_day(day: str) -> list:
    if len(day) == 2 and day[0] == '0':
        day = day[1]

    if not day in ALLOWED_DAYS:
        return None

    if day in ALLOWED_MISSING:
        return []

    assert 2 >= len(day) >= 1

    label = []

    for digit in day:
        label.append(MAP_DIGITS[int(digit)])

    return label


def _format_month(month: str) -> list:
    if len(month) == 2 and month[0] == '0':
        month = month[1]

    if not month in ALLOWED_MONTHS:
        return None

    if month in ALLOWED_MISSING:
        return []

    return [MAP_MONTHS[int(month)]]


def _format_year(year: str) -> list:
    if not year in ALLOWED_YEARS:
        return None

    if year in ALLOWED_MISSING:
        return []

    assert 4 >= len(year) >= 1

    label = []

    for digit in year:
        label.append(MAP_DIGITS[int(digit)])

    return label


LOOKUP_DAY_PRED_CLEAN = {
    'DD': {tuple(_format_day(x)): x for x in ALLOWED_DAYS},
    }
LOOKUP_MONTH_PRED_CLEAN = {
    'M': {tuple(_format_month(x)): x for x in ALLOWED_MONTHS},
    }
LOOKUP_YEAR_PRED_CLEAN = {
    'YYYY': {tuple(_format_year(x)): x for x in ALLOWED_YEARS},
    }


def _clean_day(day: np.ndarray) -> str:
    return LOOKUP_DAY_PRED_CLEAN['DD'].get(tuple(day), 'InvalidPrediction')


def _clean_month(month: np.ndarray) -> str:
    return LOOKUP_MONTH_PRED_CLEAN['M'].get(tuple(month), 'InvalidPrediction')


def _clean_year(year: np.ndarray) -> str:
    return LOOKUP_YEAR_PRED_CLEAN['YYYY'].get(tuple(year), 'InvalidPrediction')



def transform_label_dd_m_yyyy(raw_input: str) -> np.ndarray: # pylint: disable=C0116
    date = _sanitize(raw_input)

    if date is None:
        return None

    date_split = date.split(':')

    try:
        day, month = date_split[:2]
    except ValueError: # Not able to be split, i.e. bad label
        return None

    if len(date_split) == 3:
        year = date_split[2]
    else:
        year = ','

    try:
        label = [
            BOS_IDX,
            *_format_day(day),
            SEP_IDX,
            *_format_month(month),
            SEP_IDX,
            *_format_year(year),
            EOS_IDX,
            ]
    except TypeError: # At least 1 None return
        return None

    # Max. length = 1 + 2 + 1 + 1 + 1 + 4 + 1 == 11
    # If len(label) == max. length, add 0 PAD_IDX. Otherwise until total length 11
    label += [PAD_IDX] * (11 - len(label))

    label = np.array(label)

    cleaned = clean_pred_dd_m_yyyy(label, False)

    if ':'.join((day.lstrip('0'), month.lstrip('0'), year)) != cleaned:
        raise ValueError(raw_input, date, label, cleaned)

    return label.astype('float')


def clean_pred_dd_m_yyyy(raw_pred: np.ndarray, assert_consistency: bool = True) -> str: # pylint: disable=C0116
    if len(raw_pred) > 11:
        mod_pred = raw_pred[:11]
    elif len(raw_pred) < 11:
        mod_pred = np.concatenate([raw_pred, np.array([PAD_IDX] * (11 - len(raw_pred)))])
    else:
        mod_pred = raw_pred

    # No longer trivial to go back -- what if not exactly 2 SEPERATOR, what if
    # incorrectly placed EoS... Currently very strong requirements to not cast
    # to incorrect prediction.

    is_sep = mod_pred == SEP_IDX
    is_bos = mod_pred == BOS_IDX
    is_eos = mod_pred == EOS_IDX

    if is_sep.sum() == 2 and is_eos.sum() >= 1 and is_bos.sum() >= 1:
        sep1, sep2 = np.where(is_sep)[0]
        min_eos = min(np.where(is_eos)[0])
        max_bos = max(np.where(is_bos)[0])

        assert min_eos > sep2
        assert max_bos < sep1
        # what to do otherwise? Also, currently discard all after min_eos

        day = _clean_day(mod_pred[(max_bos + 1):sep1])
        month = _clean_month(mod_pred[(sep1 + 1):sep2])
        year = _clean_year(mod_pred[(sep2 + 1):min_eos])
    else:
        day = 'InvalidPrediction'
        month = 'InvalidPrediction'
        year = 'InvalidPrediction'

    clean = ':'.join((day, month, year))

    if assert_consistency:
        transformed_clean = transform_label_dd_m_yyyy(clean)

        if not (transformed_clean is None or all(mod_pred.astype('float') == transformed_clean)):
            raise ValueError(raw_pred, mod_pred, clean, transformed_clean)

    return clean


class Seq2SeqDateFormatter(): # pylint: disable=C0115, R0903
    map_format = {
        'dd-m-yyyy': (transform_label_dd_m_yyyy, clean_pred_dd_m_yyyy),
        }
    map_num_classes = {
        'dd-m-yyyy': [max(MAP_MONTHS.values()) + 1] * 11,
        }

    def __init__(self, label_format):
        warning_str = f'''
        Use of {__name__}.{self.__class__.__name__} formatter is no longer
        supported and may be removed in a future version.
        '''
        warning_str = ' '.join(warning_str.split('\n')).strip()
        warning_str = ' '.join(warning_str.split())
        warnings.warn(warning_str, DeprecationWarning)

        self.transform_label, self.clean_pred = self.map_format[label_format]
        self.num_classes = self.map_num_classes[label_format]


@register_legacy_formatter
def seq2seq_dates_ddmyyyy() -> Seq2SeqDateFormatter:
    return Seq2SeqDateFormatter('dd-m-yyyy')
