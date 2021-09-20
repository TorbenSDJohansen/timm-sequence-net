# -*- coding: utf-8 -*-
"""
Created on Fri Apr  9 14:31:51 2021

@author: sa-tsdj

To add anoter set of model settings, write and import the appropriate file and
add it to MODEL_SETTINGS.
"""


from . import imagenet, dc_manual, uscensus_names


__all__ = ['MODEL_SETTINGS']

def _explode_settings(settings: dict) -> dict:
    exploded = {}

    for key, value in settings.items():
        for subkey, subsettings in value.items():
            exploded['.'.join((key, subkey))] = subsettings

    return exploded


MODEL_SETTINGS = _explode_settings({
    'imagenet': imagenet.SETTINGS,
    'dc-manual': dc_manual.SETTINGS,
    'us-census': uscensus_names.SETTINGS,
    })

assert len(MODEL_SETTINGS.values()) == len(set(MODEL_SETTINGS.values()))
