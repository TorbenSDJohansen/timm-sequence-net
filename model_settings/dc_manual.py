# -*- coding: utf-8 -*-
"""
Created on Fri Aug 20 08:23:48 2021

@author: sa-tsdj
"""


from . import settings
from .formatters.dare_date_formatter import DAREDateFormatter


FORMATTER = DAREDateFormatter('dd-m-yyyy')

BASE = {
    'data': {
        'cells': ['BirthDates', 'DeathDates'],
        'root_labels': 'Y:/RegionH/Scripts/users/tsdj/storage/labels-root/non-cihvr/',
        'root_images': 'Z:/data_cropouts/DeathCertificates_B/',
    },
    'network': {'output_sizes': [4, 10, 14, 11, 11, 11, 11]},
    'datagen': {
        'height': 160, 'width': 352, # to match DateNet - not super important
        'resize_method': 'resize_pad',
        },
    'formatter': {
        'transform_label': FORMATTER.transform_label,
        'clean_pred': FORMATTER.clean_pred,
        },
    }

SETTINGS = {
    'base': settings.ModelSettings.constructor(BASE),
    }
