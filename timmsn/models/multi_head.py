# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


from typing import Union, List, Tuple, Optional

from torch import nn, Tensor

from timm.models.layers import SelectAdaptivePool2d

from .layers import SequenceEstimator, SequenceEstimatorDense
from .registry import register_classifier


_all__ = [
    'multi_head',
    'multi_head_v2',
    'multi_head_dense',
    ]

class SeqNetMultiHead(nn.Module):
    def __init__(
            self,
            feature_extractor: nn.Module,
            num_classes: Union[List[int], Tuple[int]],
            global_pool: str,
            drop_rate: Optional[float] = None,
        ):
        super().__init__()

        nb_out_nodes = feature_extractor.num_features
        feature_extractor.reset_classifier(0) # to not waste memory on unused layer

        self.drop_rate = drop_rate if drop_rate else getattr(feature_extractor, 'drop_rate', 0)
        self.feature_extractor = feature_extractor
        self.global_pool = SelectAdaptivePool2d(pool_type=global_pool, flatten=True)

        self.dropout = nn.Dropout(self.drop_rate)
        self.classifier = SequenceEstimator(nb_out_nodes, num_classes)

    def forward_features(self, x): # pylint: disable=C0103, C0116
        return self.feature_extractor.forward_features(x)

    def forward(self, x): # pylint: disable=C0103, C0116
        x = self.forward_features(x)
        x = self.global_pool(x)
        x = self.dropout(x)
        x = self.classifier(x)

        return x


class SeqNetMultiHeadV2(SeqNetMultiHead):
    ''' Exploits `pre_logits` feature of `forward_head` from feature extractor,
    thus creating a more general approach also capable of handling ViTs, while
    also more closely resemblimg source model in terms of dropout and pooling.

    Note that this means that the arguments `global_pool` and `drop_rate` are
    no longer used, but they still need to be passed along to the base class,
    which motivats the construction this `__init__`.

    '''
    def __init__(
            self,
            feature_extractor: nn.Module,
            num_classes: Union[List[int], Tuple[int]],
            ):
        super().__init__(
            feature_extractor=feature_extractor,
            num_classes=num_classes,
            global_pool='',
            drop_rate=None,
            )

        del self.drop_rate, self.dropout, self.global_pool

    def feature_extractor_forward_head(self, x): # pylint: disable=C0103, C0116
        return self.feature_extractor.forward_head(x, pre_logits=True)

    def forward(self, x):
        x = self.forward_features(x)
        x = self.feature_extractor_forward_head(x)
        x = self.classifier(x)

        return x


class SeqNetMultiHeadDense(nn.Module):
    ''' Similar to `SeqNetMultiHeadV2`, but assumes that each elements in
    sequence has same size of vocabulary, allowing for dense implementation.

    This means that output is not a tuple but instead a Tensor of size
    [batch size, vocabulary size, sequence length]

    '''
    def __init__(
            self,
            feature_extractor: nn.Module,
            num_classes: Union[List[int], Tuple[int]],
            ):
        super().__init__()

        nb_out_nodes = feature_extractor.num_features
        feature_extractor.reset_classifier(0) # to not waste memory on unused layer

        self.feature_extractor = feature_extractor
        self.classifier = SequenceEstimatorDense(nb_out_nodes, num_classes)

    def feature_extractor_forward_head(self, x: Tensor) -> Tensor: # pylint: disable=C0103, C0116
        return self.feature_extractor.forward_head(x, pre_logits=True)

    def forward(self, x: Tensor) -> Tensor: # pylint: disable=C0103, C0116
        x = self.forward_features(x)
        x = self.feature_extractor_forward_head(x)
        x = self.classifier(x)

        return x


@register_classifier
def multi_head(
        feature_extractor: nn.Module,
        num_classes: List[int],
        drop_rate: Optional[float] = None,
        **kwargs,
        ):
    return SeqNetMultiHead(
        feature_extractor=feature_extractor,
        num_classes=num_classes,
        global_pool=kwargs['global_pool'],
        drop_rate=drop_rate,
        )


@register_classifier
def multi_head_v2(
        feature_extractor: nn.Module,
        num_classes: List[int],
        **kwargs,
        ):
    return SeqNetMultiHeadV2(
        feature_extractor=feature_extractor,
        num_classes=num_classes,
        )


@register_classifier
def multi_head_dense(
        feature_extractor: nn.Module,
        num_classes: List[int],
        **kwargs,
        ):
    return SeqNetMultiHeadDense(
        feature_extractor=feature_extractor,
        num_classes=num_classes,
        )
