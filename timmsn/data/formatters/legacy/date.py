# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

"""


import warnings

import numpy as np

from ..registry import register_legacy_formatter


__all__ = ['DateFormatter']

ALLOWED_SEPS = {' ', '-', ':', '/', '.'}
ALLOWED_MISSING = {','} # Use to handle emtpy returns, "," is from CIHVR

# The days and months are left-stripped for 0, meaning that "01" is still
# covered by the following.

ALLOWED_DAYS = {str(x) for x in range(1, 32)}
ALLOWED_DAYS = ALLOWED_DAYS.union(ALLOWED_MISSING)

ALLOWED_MONTHS = {str(x) for x in range(1, 13)}
ALLOWED_MONTHS = ALLOWED_MONTHS.union('"')
ALLOWED_MONTHS = ALLOWED_MONTHS.union(ALLOWED_MISSING)

ALLOWED_YEARS = {str(x) for x in range(0, 3000)}
ALLOWED_YEARS = ALLOWED_YEARS.union({f'0{x}' for x in range(0, 10)})
ALLOWED_YEARS = ALLOWED_YEARS.union({f'00{x}' for x in range(0, 10)})
ALLOWED_YEARS = ALLOWED_YEARS.union({f'000{x}' for x in range(0, 10)})
ALLOWED_YEARS = ALLOWED_YEARS.union({f'0{x}' for x in range(10, 100)})
ALLOWED_YEARS = ALLOWED_YEARS.union({f'00{x}' for x in range(10, 100)})
ALLOWED_YEARS = ALLOWED_YEARS.union({f'0{x}' for x in range(100, 1000)})
ALLOWED_YEARS = ALLOWED_YEARS.union(ALLOWED_MISSING)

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


def _format_day2d(day: str) -> list:
    if len(day) == 2 and day[0] == '0':
        day = day[1]

    if not day in ALLOWED_DAYS:
        return None

    if day in ALLOWED_MISSING:
        return [0, 0]

    if len(day) == 1:
        return [0, int(day)]

    return [int(day[0]), int(day[1])]


def _format_month1d(month: str) -> list:
    if len(month) == 2 and month[0] == '0':
        month = month[1]

    if not month in ALLOWED_MONTHS:
        return None

    if month in ALLOWED_MISSING:
        return [0]

    if month == '"':
        return [13]

    return [int(month)]


def _format_year2d(year: str) -> list:
    if not year in ALLOWED_YEARS:
        return None

    if year in ALLOWED_MISSING:
        return [10, 10]

    year = year[-2:]

    if len(year) == 1:
        return [10, int(year)]

    if len(year) == 2:
        return [int(year[0]), int(year[1])]

    raise ValueError(year)


def _format_year4d(year: str) -> list:
    if not year in ALLOWED_YEARS:
        return None

    if year in ALLOWED_MISSING:
        return [10, 10, 10, 10]

    if len(year) == 1:
        return [10, 10, 10, int(year)]

    if len(year) == 2:
        return [10, 10, int(year[0]), int(year[1])]

    if len(year) == 3:
        return [10, int(year[0]), int(year[1]), int(year[2])]

    if len(year) == 4:
        return [int(year[0]), int(year[1]), int(year[2]), int(year[3])]

    raise ValueError(year)


LOOKUP_DAY_PRED_CLEAN = {
    'DD': {tuple(_format_day2d(x)): x for x in ALLOWED_DAYS},
    }
LOOKUP_MONTH_PRED_CLEAN = {
    'M': {tuple(_format_month1d(x)): x for x in ALLOWED_MONTHS},
    }
LOOKUP_YEAR_PRED_CLEAN = {
    'YY': {tuple(_format_year2d(x)): x[-2:] for x in ALLOWED_YEARS},
    'YYYY': {tuple(_format_year4d(x)): x for x in ALLOWED_YEARS},
    }


def _clean_day2d(day: np.ndarray) -> str:
    return LOOKUP_DAY_PRED_CLEAN['DD'].get(tuple(day), 'InvalidPrediction')


def _clean_month1d(month: np.ndarray) -> str:
    return LOOKUP_MONTH_PRED_CLEAN['M'].get(tuple(month), 'InvalidPrediction')


def _clean_year2d(year: np.ndarray) -> str:
    return LOOKUP_YEAR_PRED_CLEAN['YY'].get(tuple(year), 'InvalidPrediction')


def _clean_year4d(year: np.ndarray) -> str:
    return LOOKUP_YEAR_PRED_CLEAN['YYYY'].get(tuple(year), 'InvalidPrediction')


def transform_label_dd_m(raw_input: str) -> np.ndarray: # pylint: disable=C0116
    date = _sanitize(raw_input)

    if date is None:
        return None

    try:
        day, month = date.split(':')[:2]
    except ValueError: # Not able to be split, i.e. bad label
        return None

    try:
        label = _format_day2d(day) + _format_month1d(month)
    except TypeError: # At least 1 None return
        return None
    label = np.array(label)

    cleaned = clean_pred_dd_m(label, False)

    if ':'.join((day.lstrip('0'), month.lstrip('0'))) != cleaned:
        raise ValueError(raw_input, date, label, cleaned)

    return label.astype('float') # [4, 10, 14]


def clean_pred_dd_m(raw_pred: np.ndarray, assert_consistency: bool = True) -> str: # pylint: disable=C0116
    assert len(raw_pred) == 3

    day = _clean_day2d(raw_pred[:2])
    month = _clean_month1d(raw_pred[2:])

    clean = ':'.join((day, month))

    if assert_consistency:
        transformed_clean = transform_label_dd_m(clean)

        if not (transformed_clean is None or all(raw_pred.astype('float') == transformed_clean)):
            raise ValueError(raw_pred, clean, transformed_clean)

    return clean


def transform_label_dd_m_yy(raw_input: str) -> np.ndarray: # pylint: disable=C0116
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
        label = _format_day2d(day) + _format_month1d(month) + _format_year2d(year)
    except TypeError: # At least 1 None return
        return None
    label = np.array(label)

    cleaned = clean_pred_dd_m_yy(label, False)

    if ':'.join((day.lstrip('0'), month.lstrip('0'), year[-2:])) != cleaned:
        raise ValueError(raw_input, date, label, cleaned)

    return label.astype('float') # [4, 10, 14, 11, 11]


def clean_pred_dd_m_yy(raw_pred: np.ndarray, assert_consistency: bool = True) -> str: # pylint: disable=C0116
    assert len(raw_pred) == 5

    day = _clean_day2d(raw_pred[:2])
    month = _clean_month1d(raw_pred[2:3])
    year = _clean_year2d(raw_pred[3:])

    clean = ':'.join((day, month, year))

    if assert_consistency:
        transformed_clean = transform_label_dd_m_yy(clean)

        if not (transformed_clean is None or all(raw_pred.astype('float') == transformed_clean)):
            raise ValueError(raw_pred, clean, transformed_clean)

    return clean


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
        label = _format_day2d(day) + _format_month1d(month) + _format_year4d(year)
    except TypeError: # At least 1 None return
        return None
    label = np.array(label)

    cleaned = clean_pred_dd_m_yyyy(label, False)

    if ':'.join((day.lstrip('0'), month.lstrip('0'), year)) != cleaned:
        raise ValueError(raw_input, date, label, cleaned)

    return label.astype('float') # [4, 10, 14, 11, 11, 11, 11]


def clean_pred_dd_m_yyyy(raw_pred: np.ndarray, assert_consistency: bool = True) -> str: # pylint: disable=C0116
    assert len(raw_pred) == 7

    day = _clean_day2d(raw_pred[:2])
    month = _clean_month1d(raw_pred[2:3])
    year = _clean_year4d(raw_pred[3:])

    clean = ':'.join((day, month, year))

    if assert_consistency:
        transformed_clean = transform_label_dd_m_yyyy(clean)

        if not (transformed_clean is None or all(raw_pred.astype('float') == transformed_clean)):
            raise ValueError(raw_pred, clean, transformed_clean)

    return clean


class DateFormatter(): # pylint: disable=C0115, R0903
    map_format = {
        'dd-m': (transform_label_dd_m, clean_pred_dd_m),
        'dd-m-yy': (transform_label_dd_m_yy, clean_pred_dd_m_yy),
        'dd-m-yyyy': (transform_label_dd_m_yyyy, clean_pred_dd_m_yyyy),
        }
    map_num_classes = {
        'dd-m': [4, 10, 14],
        'dd-m-yy': [4, 10, 14, 11, 11],
        'dd-m-yyyy': [4, 10, 14, 11, 11, 11, 11],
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


def dates(formatting: str) -> DateFormatter:
    return DateFormatter(formatting)


@register_legacy_formatter
def dates_ddm() -> DateFormatter:
    return dates('dd-m')


@register_legacy_formatter
def dates_ddmyy() -> DateFormatter:
    return dates('dd-m-yy')


@register_legacy_formatter
def dates_ddmyyyy() -> DateFormatter:
    return dates('dd-m-yyyy')
