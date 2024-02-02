# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


from typing import Callable, Dict

import torch


__all__ = [
    'is_classifier',
    'classifier_entrypoint',
    'list_classifiers',
    'register_classifier',
    ]

# Mapping of classifier names to entrypoint fns
_CLASSIFIER_ENTRYPOINTS: Dict[str, Callable[..., torch.nn.Module]] = {}

def register_classifier(func: Callable):
    ''' Use @ decorator to add a classifier.
    '''
    # add classifier to __all__ in module
    classifier_name = func.__name__

    # add entries to registry dict
    _CLASSIFIER_ENTRYPOINTS[classifier_name] = func

    return func


def list_classifiers() -> list:
    ''' List all classifiers.
    '''
    all_classifiers = _CLASSIFIER_ENTRYPOINTS.keys()

    return list(sorted(all_classifiers))


def is_classifier(classifier_name: str) -> bool:
    """ Check if a classifier name exists.
    """
    return classifier_name in _CLASSIFIER_ENTRYPOINTS


def classifier_entrypoint(classifier_name: str) -> Callable:
    """Fetch a classifier entrypoint for specified classifier name.
    """
    return _CLASSIFIER_ENTRYPOINTS[classifier_name]
