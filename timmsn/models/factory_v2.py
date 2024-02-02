"""
@author: sa-tsdj

"""


import importlib
import inspect

from typing import List, Optional, Set, Tuple, Union

import torch

try:
    from timm.models.registry import _model_to_module
except ImportError: # for newer versions of timm
    from timm.models._registry import _model_to_module

from timm.models import create_model as timm_create_model

from .helpers import load_checkpoint
from .registry import is_classifier, list_classifiers, classifier_entrypoint


def _find_fe_constructor_args(name: str) -> Set[str]:
    ''' Very "hacky" method to obtain the **kwargs passable to a model from
    timm (i.e. a feature extractor in this context), useful to identify which
    variables one can pass to constructor as part of **kwargs.
    '''
    name = name.split('.')[0] # discard part related to weights of model
    module_name = _model_to_module[name]
    module = importlib.import_module(f'timm.models.{module_name}', package=None)
    parts = [getattr(module, x) for x in dir(module)]
    class_parts = [x for x in parts if inspect.isclass(x)]
    nn_modules = [x for x in class_parts if issubclass(x, torch.nn.Module)]
    varnames = [x.__init__.__code__.co_varnames for x in nn_modules]

    unique_varnames = set()

    for list_of_varnames in varnames:
        for varname in list_of_varnames:
            unique_varnames.add(varname)

    return unique_varnames


def create_model_v2(
        feature_extractor_name: str,
        image_size: Union[List[int], Tuple[int]],
        classifier_name: str,
        tl_from_input_size: Optional[List[int]] = None,
        sqnet_version: str = 'v2',
        pretrained=False,
        checkpoint_path: str = '',
        scriptable=None,
        exportable=None,
        no_jit=None,
        drop_modules=None,
        **kwargs,
    ) -> torch.nn.Module:
    if sqnet_version == 'v1': # TODO perhaps also not allow v2?
        raise ValueError('create_model_v2 does not support depreceated v1 models')

    # TODO consider to move num_classes to required arg from **kwargs
    num_classes = kwargs['num_classes'] if 'num_classes' in kwargs else None

    if not isinstance(num_classes, list):
        raise TypeError('create_model_v2 requires list of classes')

    kwargs['num_classes'] = None

    # When constructing, e.g., ViTs, need to pass in appropriate img_size, but
    # this is not always a permissible key word argument, such as for models
    # including EfficientNetV2. Thus need to first identify whether img_size
    # is a permissible key word argument.
    if 'img_size' in _find_fe_constructor_args(feature_extractor_name):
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
        load_checkpoint(
            model=model,
            checkpoint_path=checkpoint_path,
            to_drop=drop_modules,
            tl_from_input_size=tl_from_input_size,
            )

    return model
