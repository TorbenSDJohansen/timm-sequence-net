# -*- coding: utf-8 -*-
"""
Created on Fri Aug 20 08:23:48 2021

@author: sa-tsdj
"""


import os

from . import settings
from .formatters.imagenet import transform_label, clean_pred


def _get_imagenet_cells():
    return os.listdir(r'W:\BDADSharedData\tsdj-transfer\ImageNet\train')


IMAGE_DATA = {
    'train': settings.ImageData(
        cells=_get_imagenet_cells(),
        root_labels='W:/BDADSharedData/tsdj-transfer/ImageNet/labels/train/',
        root_images='W:/BDADSharedData/tsdj-transfer/ImageNet/train/',
        ),
    'test': settings.ImageData(
        cells=_get_imagenet_cells(),
        root_labels='W:/BDADSharedData/tsdj-transfer/ImageNet/labels/val/',
        root_images='W:/BDADSharedData/tsdj-transfer/ImageNet/val/'
        ),
    'predict': None,
    }

# BASE MODEL
BASE = {
    'network': {'output_sizes': [1000]},
    'optimizer': {},
    'scheduler': {},
    'datagen': {'height': 224, 'width': 224, 'batch_size': 256, 'share_val': 10_000},
    'formatter': {
        'transform_label': transform_label,
        'clean_pred': clean_pred,
        },
    }

SETTINGS = {
    'base': settings.ModelSettings.constructor_prespecified_data(IMAGE_DATA, BASE),
    }
