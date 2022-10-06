# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


from typing import Union, List, Tuple

from timm.models import create_model as timm_create_model

from .helpers import load_checkpoint
from .registry import is_classifier, list_classifiers, classifier_entrypoint


def create_model_v2(
        feature_extractor_name: str,
        image_size: Union[List[int], Tuple[int]],
        classifier_name: str,
        sqnet_version: str = 'v2',
        pretrained=False,
        checkpoint_path='',
        scriptable=None,
        exportable=None,
        no_jit=None,
        drop_modules=None,
        **kwargs,
    ):
    if sqnet_version == 'v1': # TODO perhaps also not allow v2?
        raise ValueError('create_model_v2 does not support depreceated v1 models')

    # TODO consider to move num_classes to required arg from **kwargs
    num_classes = kwargs['num_classes'] if 'num_classes' in kwargs else None

    if not isinstance(num_classes, list):
        raise TypeError('create_model_v2 requires list of classes')

    kwargs['num_classes'] = None

    # timm_create_model uses `img_size` as name. However, not all models have
    # an arg 'img_size', so the below insertion breaks construction of such
    # models, e.g., EfficientNetV2´, if not done conditionally.
    if 'image_size' in kwargs:
        kwargs['img_size'] = image_size[1:]

    feature_extractor = timm_create_model(
        feature_extractor_name,
        pretrained=pretrained,
        checkpoint_path='', # Force not loading checkpoint before rebuilt
        scriptable=scriptable,
        exportable=exportable,
        no_jit=no_jit,
        **kwargs,
        )

    if not is_classifier(classifier_name):
        raise ValueError(f'Classifier {classifier_name} not in list of available ones: {list_classifiers()}')

    pooling = kwargs.get('global_pool', None)
    drop_rate = kwargs.get('drop_rate', None)

    model_fn = classifier_entrypoint(classifier_name)
    model = model_fn(
        feature_extractor=feature_extractor,
        num_classes=num_classes,
        image_size=image_size,
        drop_rate=drop_rate,
        global_pool=pooling,
        )

    if checkpoint_path:
        load_checkpoint(model, checkpoint_path, to_drop=drop_modules)

    return model
