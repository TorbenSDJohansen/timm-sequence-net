# -*- coding: utf-8 -*-
"""
Created on Thu Sep  2 16:05:31 2021

@author: sa-tsdj
"""


import torch

from torch import nn

from timm.models import load_checkpoint

from timm.models import create_model as timm_create_model

from .layers import SequenceEstimator


CLASSIFIERS = {
    'multi-branch': SequenceEstimator,
    }

def _build_classifier(classifier: str, input_size: int, output_sizes: list or tuple):
    assert classifier in CLASSIFIERS.keys()
    builder = CLASSIFIERS[classifier]

    return builder(input_size=input_size, output_sizes=output_sizes)


def _get_in_size(layer):
    if isinstance(layer, torch.nn.Conv2d):
        return layer.in_channels

    if isinstance(layer, torch.nn.Linear):
        return layer.in_features

    raise Exception(layer)


def _extract_timm_feature_extractor(model):
    if hasattr(model, 'fc'):
        fc_in = _get_in_size(model.fc)
        pool_type = model.global_pool.pool_type
    elif hasattr(model, 'classifier'):
        fc_in = _get_in_size(model.classifier)
        pool_type = model.global_pool.pool_type
    elif hasattr(model, 'classif'):
        fc_in = _get_in_size(model.classif)
        pool_type = model.global_pool.pool_type
    elif hasattr(model, 'last_linear'):
        fc_in = _get_in_size(model.last_linear)
        pool_type = model.global_pool.pool_type
    elif hasattr(model, 'head'):
        if isinstance(model.head, torch.nn.Linear):
            fc_in = _get_in_size(model.head)
            try:
                pool_type = model.head.global_pool.pool_type
            except AttributeError:
                pool_type = ''
        else:
            fc_in = _get_in_size(model.head.fc)
            pool_type = model.head.global_pool.pool_type
    else:
        raise Exception

    model.reset_classifier(0, pool_type)

    return model, fc_in

class SequenceNet(nn.Module):
    def __init__( # pylint: disable=R0913
            self,
            feature_extractor: nn.Module,
            classifier: str,
            out_nodes: int,
            output_sizes: list or tuple,
        ):
        super(SequenceNet, self).__init__()

        self.feature_extractor = feature_extractor
        self.classifier = _build_classifier(classifier, out_nodes, output_sizes)

    def forward(self, x): # pylint: disable=W0221
        x = self.feature_extractor(x)
        x = self.classifier(x)

        return x


def create_model(
        args,
        model_name,
        classifier: str = 'multi-branch',
        pretrained=False,
        checkpoint_path='',
        scriptable=None,
        exportable=None,
        no_jit=None,
        **kwargs,
    ): # matching "signature" aside from classifier... now time to "hack" it together
    num_classes = kwargs['num_classes'] if 'num_classes' in kwargs else None

    if isinstance(num_classes, list):
        kwargs['num_classes'] = None

    model = timm_create_model(
        model_name,
        pretrained=pretrained,
        checkpoint_path='', # Force not loading checkpoint before rebuilt
        scriptable=scriptable,
        exportable=exportable,
        no_jit=no_jit,
        **kwargs,
        )

    if isinstance(num_classes, list):
        if args.local_rank == 0:
            print(f'Setting up custom SequenceNet model with sequence {num_classes}!')
        model, out_nodes = _extract_timm_feature_extractor(model)
        model = SequenceNet(model, classifier, out_nodes, num_classes)

    if checkpoint_path:
        load_checkpoint(model, checkpoint_path)

    return model
