# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


from typing import List, Optional

from torch import nn, Tensor

from .layers import TransformerDecoder
from .registry import register_classifier


__all__ = [
    'seq2seq_l3_h8_512',
    'seq2seq_l2_h8_512',
    'seq2seq_l1_h8_512',
    ]

class ImageSeq2Seq(nn.Module):
    def __init__(
            self,
            feature_extractor: nn.Module,
            num_classes: List[int],
            num_decoder_layers: Optional[int] = 3,
            num_decoder_heads: Optional[int] = 8,
            dim_feedforward: Optional[int] = 512,
            drop_rate: Optional[float] = None,
            ):
        super().__init__()

        self.seq_len: int = len(num_classes)
        self.num_classes: int = max(num_classes)  + 1
        self.drop_rate = drop_rate if drop_rate else getattr(feature_extractor, 'drop_rate', 0)

        feature_extractor.reset_classifier(0) # to not waste memory on unused layer
        self.encoder = feature_extractor

        self.decoder = TransformerDecoder(
            num_decoder_layers=num_decoder_layers,
            emb_size=self.encoder.num_features,
            nhead=num_decoder_heads,
            vocab_size=self.num_classes,
            dim_feedforward=dim_feedforward,
            dropout=self.drop_rate,
            )

    def encode(self, image: Tensor): # encoder pass, pylint: disable=C0116
        return self.encoder.forward_features(image)

    def decode( # decoder pass with classification, pylint: disable=C0116
            self,
            memory: Tensor, # i.e., encoded image
            target: Tensor,
            target_mask: Tensor,
            target_padding_mask: Tensor,
            ):
        return self.decoder(memory, target, target_mask, target_padding_mask)

    def decoder_features( # decoder pass without classification, pylint: disable=C0116
            self,
            memory: Tensor,
            target: Tensor,
            target_mask: Tensor,
            target_padding_mask: Tensor,
            ):
        decoded_features = self.decoder.forward_features(
            memory, target, target_mask, target_padding_mask,
            )

        return decoded_features # (B, Seq[target], Features)

    def forward_features( # encoder -> decoder pass without classification, pylint: disable=C0116
            self,
            image: Tensor,
            target: Tensor,
            target_mask: Tensor,
            target_padding_mask: Tensor,
            ):
        memory = self.encode(image)
        decoded_features = self.decoder_features(
            memory, target, target_mask, target_padding_mask,
            )

        return decoded_features # (B, Seq[target], Features)

    def forward( # encoder -> decoder pass with classification, pylint: disable=C0116
            self,
            image: Tensor,
            target: Tensor,
            target_mask: Tensor,
            target_padding_mask: Tensor,
            ):
        memory = self.encode(image)
        out = self.decoder(memory, target, target_mask, target_padding_mask)

        return out # (B, Seq[target], vocab_size)


class ImageConv2Seq(ImageSeq2Seq):
    ''' Use when encoder is a convolutional network and thus the forward
    features method returns shape [B, C, H, W]
    '''
    def encode(self, image: Tensor): # encoder pass, pylint: disable=C0116
        out = self.encoder.forward_features(image)
        out = out.flatten(2).transpose(1, 2)

        return out


@register_classifier
def seq2seq_l1_h8_512(
        feature_extractor: nn.Module,
        num_classes: List[int],
        drop_rate: Optional[float] = None,
        **kwargs, # pylint: disable=W0613
        ):
    return ImageSeq2Seq(
        feature_extractor=feature_extractor,
        num_classes=num_classes,
        num_decoder_layers=1,
        num_decoder_heads=8,
        dim_feedforward=512,
        drop_rate=drop_rate,
        )


@register_classifier
def seq2seq_l2_h8_512(
        feature_extractor: nn.Module,
        num_classes: List[int],
        drop_rate: Optional[float] = None,
        **kwargs, # pylint: disable=W0613
        ):
    return ImageSeq2Seq(
        feature_extractor=feature_extractor,
        num_classes=num_classes,
        num_decoder_layers=2,
        num_decoder_heads=8,
        dim_feedforward=512,
        drop_rate=drop_rate,
        )


@register_classifier
def seq2seq_l3_h8_512(
        feature_extractor: nn.Module,
        num_classes: List[int],
        drop_rate: Optional[float] = None,
        **kwargs, # pylint: disable=W0613
        ):
    return ImageSeq2Seq(
        feature_extractor=feature_extractor,
        num_classes=num_classes,
        num_decoder_layers=3,
        num_decoder_heads=8,
        dim_feedforward=512,
        drop_rate=drop_rate,
        )


@register_classifier
def conv2seq_l3_h8_512(
        feature_extractor: nn.Module,
        num_classes: List[int],
        drop_rate: Optional[float] = None,
        **kwargs, # pylint: disable=W0613
        ):
    return ImageConv2Seq(
        feature_extractor=feature_extractor,
        num_classes=num_classes,
        num_decoder_layers=3,
        num_decoder_heads=8,
        dim_feedforward=512,
        drop_rate=drop_rate,
        )
