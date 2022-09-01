# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


from typing import Tuple, List, Union, Optional

import torch

from torch import nn

from .layers import RecurrentCTCEstimator
from .registry import register_classifier


_all__ = [
    'ctc_gru_h128_l2',
    'ctc_lstm_h128_l2',
    ]

class SeqNetCTC(nn.Module):
    def __init__(
            self,
            feature_extractor: nn.Module,
            num_classes: List[int],
            image_size: Union[List[int], Tuple[int]],
            hidden_size: Optional[int] = 128,
            num_recurrent_layers: Optional[int] = 1,
            recurrent_layer_type: Optional[str] = 'gru',
            drop_rate: Optional[float] = None,
            ):
        super().__init__()

        self.seq_len: int = len(num_classes)
        self.blank: int = max(num_classes)
        self.num_classes: int = self.blank  + 1
        self.drop_rate = drop_rate if drop_rate else getattr(feature_extractor, 'drop_rate', 0)

        feature_extractor.reset_classifier(0) # to not waste memory on unused layer
        self.feature_extractor = feature_extractor
        self.image_size = image_size
        self._scan_feature_size()

        if not self.seq_len <= self.width:
            err_str = 'Sequence length longer than downsampled width. '
            err_str += 'This does not allow for a prediction of sufficient length. '
            err_str += 'Use wider images or shorter sequences. '
            err_str += f'Image size: {self.image_size}. '
            err_str += f'Downsampled width: {self.width}. '
            err_str += f'Sequence length: {self.seq_len}.'

            raise ValueError(err_str)

        self.classifier = RecurrentCTCEstimator(
            input_size=self.recurrent_input_size,
            hidden_size=hidden_size,
            num_classes=self.num_classes,
            num_layers=num_recurrent_layers,
            bias=False,
            dropout=self.drop_rate,
            bidirectional=True,
            proj_size=0,
            layer_type=recurrent_layer_type,
            log_softmax=False,
            )

    def _scan_feature_size(self):
        out = self.forward_features(torch.zeros(1, *self.image_size)) # pylint: disable=E1101
        num_features, self.height, self.width = out.shape[1:]
        self.recurrent_input_size = num_features * self.height

    def forward_features(self, x): # pylint: disable=C0103, C0116
        return self.feature_extractor.forward_features(x)

    def forward(self, x): # pylint: disable=C0103, C0116
        x = self.forward_features(x)
        x = self.classifier(x)

        return x


@register_classifier
def ctc_gru_h128_l2(
        feature_extractor: nn.Module,
        num_classes: List[int],
        image_size: Union[List[int], Tuple[int]],
        drop_rate: Optional[float] = None,
        **kwargs, # pylint: disable=W0613
        ):
    return SeqNetCTC(
        feature_extractor=feature_extractor,
        num_classes=num_classes,
        image_size=image_size,
        hidden_size=128,
        num_recurrent_layers=2,
        recurrent_layer_type='gru',
        drop_rate=drop_rate,
        )


@register_classifier
def ctc_lstm_h128_l2(
        feature_extractor: nn.Module,
        num_classes: List[int],
        image_size: Union[List[int], Tuple[int]],
        drop_rate: Optional[float] = None,
        **kwargs, # pylint: disable=W0613
        ):
    return SeqNetCTC(
        feature_extractor=feature_extractor,
        num_classes=num_classes,
        image_size=image_size,
        hidden_size=128,
        num_recurrent_layers=2,
        recurrent_layer_type='lstm',
        drop_rate=drop_rate,
        )
