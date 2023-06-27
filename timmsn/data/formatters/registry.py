# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

"""

import types

from typing import List


__all__ = [
    'list_formatters',
    'is_formatter',
    'formatter_entrypoint',
    'register_formatter',
    'register_legacy_formatter',
    ]

_FORMATTER_ENTRYPOINTS = {}  # mapping of formatter names to entrypoint fns

def register_formatter(func: types.FunctionType) -> types.FunctionType:
    ''' Use @ decorator to add a formatter.
    '''
    # add formatter to __all__ in module
    formatter_name = func.__name__

    # check formatter is not re-defined (if multiple with same name)
    if formatter_name in _FORMATTER_ENTRYPOINTS:
        raise NameError(f'Trying to re-define formatter not allowed: {formatter_name}')

    # add entries to registry dict
    _FORMATTER_ENTRYPOINTS[formatter_name] = func

    return func


def register_legacy_formatter(func: types.FunctionType) -> types.FunctionType:
    ''' Use @ decorator to add a legacy formatter. Note that its registered
    name will be legacy.FUNCTION_NAME.
    '''
    # add formatter to __all__ in module
    formatter_name = '.'.join(('legacy', func.__name__))

    # check formatter is not re-defined (if multiple with same name)
    if formatter_name in _FORMATTER_ENTRYPOINTS:
        raise NameError(f'Trying to re-define formatter not allowed: {formatter_name}')

    # add entries to registry dict
    _FORMATTER_ENTRYPOINTS[formatter_name] = func

    return func


def list_formatters(include_legacy: bool = False) -> List[str]:
    ''' List all formatters.
    '''
    all_formatters = _FORMATTER_ENTRYPOINTS.keys()

    if not include_legacy:
        all_formatters = [x for x in all_formatters if not x.startswith('legacy.')]

    return list(sorted(all_formatters))


def is_formatter(formatter_name: str) -> bool:
    """ Check if a formatter name exists.
    """
    return formatter_name in _FORMATTER_ENTRYPOINTS


def formatter_entrypoint(formatter_name: str) -> types.FunctionType:
    """ Fetch a formatter entrypoint for specified formatter name.
    """
    return _FORMATTER_ENTRYPOINTS[formatter_name]
