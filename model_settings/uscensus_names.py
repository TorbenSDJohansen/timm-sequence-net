# -*- coding: utf-8 -*-
"""
Created on Sun May  9 14:23:27 2021

@author: sa-tsdj
"""


import os

from . import settings
from .formatters.name import NameFormatter


__all__ = ['SETTINGS']

LAST_NAME_FORMATTER_RM_SPACES = NameFormatter('last', 11, 1, True)
ROOT_LABELS = 'W:/BDADSharedData/USCensus/storage/labels/lastnames/'
CELLS = [x[:-4] for x in os.listdir(ROOT_LABELS) if x[-4:] == '.npy']

BASE = {
    'data': {
        'cells': CELLS,
        'root_labels': ROOT_LABELS,
        'root_images': 'W:/BDADSharedData/USCensus/storage/minipics/lastnames/surname_snippets/'
    },
    'network': {
        'output_sizes': LAST_NAME_FORMATTER_RM_SPACES.get_output_size(),
        'name': 'rm-spaces-resnet50-multi-branch',
        },
    'datagen': {'height': 95, 'width': 350, 'resize_method': 'resize_pad'},
    'formatter': {
        'transform_label': LAST_NAME_FORMATTER_RM_SPACES.transform_label,
        'clean_pred': LAST_NAME_FORMATTER_RM_SPACES.clean_pred,
        },
    }

SETTINGS = {
    'base': settings.ModelSettings.constructor(BASE),
    }
