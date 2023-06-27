# -*- coding: utf-8 -*-
"""
Created on Tue Nov 23 09:51:03 2021

@author: sa-tsdj
"""


from .registry import is_formatter, formatter_entrypoint


def create_formatter(
        formatter_name: str,
        **kwargs,
        ):
    if is_formatter(formatter_name):
        create_fn = formatter_entrypoint(formatter_name)
    else:
        raise RuntimeError(f'Unknown formatter {formatter_name}')

    formatter = create_fn(**kwargs)

    return formatter
