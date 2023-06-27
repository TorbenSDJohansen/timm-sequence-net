# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

"""

import types

from typing import Callable, List, Union


__all__ = [
    'list_formatters',
    'is_formatter',
    'formatter_entrypoint',
    'register_formatter',
    'register_legacy_formatter',
    'register_formatter_with_prefix',
    ]

_FORMATTER_ENTRYPOINTS = {}  # mapping of formatter names to entrypoint fns

ALLOWED_FORMATTER_PREFIXES = [
    'legacy',
    'example',
    ]

def _register_formatter(func: types.FunctionType, prefix: str = None):
    # add formatter to __all__ in module
    formatter_name = func.__name__

    if prefix is not None:
        if not isinstance(prefix, str):
            raise TypeError(f'prefix must be str, got {prefix}')

        if prefix not in ALLOWED_FORMATTER_PREFIXES:
            raise ValueError(f'prefix must be one of {ALLOWED_FORMATTER_PREFIXES}, got {prefix}')

        formatter_name = '.'.join((prefix, formatter_name))

    # check formatter is not re-defined (if multiple with same name)
    if formatter_name in _FORMATTER_ENTRYPOINTS:
        raise NameError(f'Trying to re-define formatter not allowed: {formatter_name}')

    # add entries to registry dict
    _FORMATTER_ENTRYPOINTS[formatter_name] = func

    return func


def register_formatter_with_prefix(arg: Union[Callable, str] = None) -> Callable:
    ''' Use @ decorator to add a formatter. Decorater works differently
    depending on whether placed above function like:
    1) @register_formatter_with_prefix
    2) register_formatter_with_prefix("some_prefix")

    In case 1), this is identical to register_formatter. In case 2), the
    formatter is added to the list of formatters with a prefix, that being the
    "some_prefix"-part, i.e., like "some_prefix.formatter_name".


    '''
    if arg is not None and not isinstance(arg, str):
        raise TypeError(f'prefix must be str, got {arg}')

    if callable(arg):
        return register_formatter

    def decorater(func: types.FunctionType):
        _register_formatter(func, prefix=arg)

        return func

    return decorater


def register_formatter(func: types.FunctionType) -> types.FunctionType:
    ''' Use @ decorator to add a formatter.
    '''
    _register_formatter(func)

    return func


def register_legacy_formatter(func: types.FunctionType) -> types.FunctionType:
    ''' Use @ decorator to add a legacy formatter. Note that its registered
    name will be legacy.FUNCTION_NAME.
    '''
    _register_formatter(func, prefix='legacy')

    return func


def _startswith_any_prefix(formatter_name: str) -> bool:
    for prefix in ALLOWED_FORMATTER_PREFIXES:
        if formatter_name.startswith(f'{prefix}.'):
            return True

    return False


def list_formatters(include_non_defaults: bool = False) -> List[str]:
    ''' List all formatters. If include_non_defaults is True, also list those
    starting with a prefix.
    '''
    all_formatters = _FORMATTER_ENTRYPOINTS.keys()

    if not include_non_defaults:
        all_formatters = [x for x in all_formatters if not _startswith_any_prefix(x)]

    return list(sorted(all_formatters))


def is_formatter(formatter_name: str) -> bool:
    """ Check if a formatter name exists.
    """
    return formatter_name in _FORMATTER_ENTRYPOINTS


def formatter_entrypoint(formatter_name: str) -> types.FunctionType:
    """ Fetch a formatter entrypoint for specified formatter name.
    """
    return _FORMATTER_ENTRYPOINTS[formatter_name]
