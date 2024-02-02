"""
@author: tsdj

"""


from typing import List, Optional, Union, Tuple

import torch

from torch import nn, Tensor

from .layers import TransformerDecoder, SequenceEstimatorDense, mask_mixer
from .registry import register_classifier


__all__ = [
    'seq2seq_l3_h8_512',
    'seq2seq_l2_h8_512',
    'seq2seq_l1_h8_512',
    ]

class ImageSeq2Seq(nn.Module):
    def __init__( # pylint: disable=R0913
            self,
            feature_extractor: nn.Module,
            num_classes: List[int],
            num_decoder_layers: int = 3,
            num_decoder_heads: int = 8,
            dim_feedforward: int = 512,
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

    def encode(self, image: Tensor) -> Tensor: # encoder pass, pylint: disable=C0116
        return self.encoder.forward_features(image)

    def decode( # decoder pass with classification, pylint: disable=C0116
            self,
            memory: Tensor, # i.e., encoded image
            target: Tensor,
            target_mask: Tensor,
            target_padding_mask: Tensor,
            ) -> Tensor:
        return self.decoder(memory, target, target_mask, target_padding_mask)

    def decoder_features( # decoder pass without classification, pylint: disable=C0116
            self,
            memory: Tensor,
            target: Tensor,
            target_mask: Tensor,
            target_padding_mask: Tensor,
            ) -> Tensor:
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
            ) -> Tensor:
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
            ) -> Tensor:
        memory = self.encode(image)
        out = self.decode(memory, target, target_mask, target_padding_mask)

        return out # (B, Seq[target], vocab_size)


class ImageConv2Seq(ImageSeq2Seq):
    ''' Use when encoder is a convolutional network and thus the forward
    features method returns shape [B, C, H, W]
    '''
    def encode(self, image: Tensor) -> Tensor: # encoder pass, pylint: disable=C0116
        out = self.encoder.forward_features(image)
        out = out.flatten(2).transpose(1, 2)

        return out


class ImageSeq2SeqAndMultiHead(ImageSeq2Seq):
    def __init__(
            self,
            mask_pq: Optional[Tuple[float, float]] = None,
            **kwargs):
        super().__init__(**kwargs)
        self.multi_head = SequenceEstimatorDense(
            input_size=self.encoder.num_features,
            output_sizes=self.num_classes,
            seq_len=self.seq_len - 1, # -1 since not predict BOS
            )
        self._weights = nn.Parameter(torch.zeros(self.seq_len - 1)) # pylint: disable=E1101
        # TODO weights could also be produced by a layer, in the most simple
        # case by a single nn.Linear on self.feature_extractor_forward_head(memory)

        if mask_pq is not None:
            assert len(mask_pq) == 2 and min(mask_pq) >= 0 and sum(mask_pq) < 1
            self.mask_transformer, self.mask_mh = mask_pq
        else:
            self.mask_transformer, self.mask_mh = None, None

    @property
    def weights(self) -> Tensor:
        return torch.sigmoid(self._weights.detach()) # pylint: disable=E1101

    def feature_extractor_forward_head(self, x: Tensor) -> Tensor: # pylint: disable=C0103, C0116
        return self.encoder.forward_head(x, pre_logits=True)

    def decode( # decoder pass with classification, pylint: disable=C0116
            self,
            memory: Tensor, # i.e., encoded image
            target: Tensor,
            target_mask: Tensor,
            target_padding_mask: Tensor,
            ) -> Tensor:
        out_transformer = self.decoder(memory, target, target_mask, target_padding_mask)
        out_transformer = out_transformer.permute(0, 2, 1)

        out_mh = self.feature_extractor_forward_head(memory)
        out_mh = self.multi_head(out_mh)

        weights = torch.sigmoid(self._weights) # pylint: disable=E1101

        out_mh = out_mh[:, :, :out_transformer.shape[-1]]
        weights = weights[:out_transformer.shape[-1]]

        if self.training and (self.mask_transformer or self.mask_mh):
            out = mask_mixer(
                out_x=out_transformer,
                out_y=out_mh,
                weights=weights,
                mask_prob_x=self.mask_transformer, # we know not None here
                mask_prob_y=self.mask_mh, # we know not None here
                )
        else:
            out = out_transformer * weights + out_mh * (1 - weights)

        out = out.permute(0, 2, 1)

        return out


@register_classifier
def seq2seq_l1_h8_512(
        feature_extractor: nn.Module,
        num_classes: List[int],
        drop_rate: Optional[float] = None,
        **kwargs, # pylint: disable=W0613
        ) -> nn.Module:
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
        ) -> nn.Module:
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
        ) -> nn.Module:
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
        ) -> nn.Module:
    return ImageConv2Seq(
        feature_extractor=feature_extractor,
        num_classes=num_classes,
        num_decoder_layers=3,
        num_decoder_heads=8,
        dim_feedforward=512,
        drop_rate=drop_rate,
        )


@register_classifier
def seq2seq_mh_mix(
        feature_extractor: nn.Module,
        num_classes: List[int],
        drop_rate: Optional[float] = None,
        **kwargs, # pylint: disable=W0613
        ) -> nn.Module:
    return ImageSeq2SeqAndMultiHead(
        feature_extractor=feature_extractor,
        num_classes=num_classes,
        num_decoder_layers=3,
        num_decoder_heads=8,
        dim_feedforward=512,
        drop_rate=drop_rate,
        )


@register_classifier
def seq2seq_mh_mix_mask25(
        feature_extractor: nn.Module,
        num_classes: List[int],
        drop_rate: Optional[float] = None,
        **kwargs, # pylint: disable=W0613
        ) -> nn.Module:
    return ImageSeq2SeqAndMultiHead(
        mask_pq=(0.25, 0.25),
        feature_extractor=feature_extractor,
        num_classes=num_classes,
        num_decoder_layers=3,
        num_decoder_heads=8,
        dim_feedforward=512,
        drop_rate=drop_rate,
        )
