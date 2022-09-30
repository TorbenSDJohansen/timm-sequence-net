# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


from torch import nn, Tensor

from .token_embedding import TokenEmbedding
from .positional_encoding import PositionalEncoding


class SequenceEstimator(nn.Module):
    ''' Creates a dense layer for each item in output_sizes with nodes defined
    by the items in output_sizes, then optionally applies a log_softmax to each
    layer.
    '''
    def __init__(self, input_size, output_sizes, log_softmax: bool = False):
        super().__init__()

        for size in output_sizes:
            assert isinstance(size, int) and size > 0

        self.log_softmax = log_softmax
        self.fc_layers = nn.ModuleList(
            [nn.Linear(input_size, size) for size in output_sizes])

    def forward(self, x): # pylint: disable=C0116, C0103
        x = [fc(x) for fc in self.fc_layers]

        if self.log_softmax:
            x = [nn.functional.log_softmax(x, dim=1) for x in x]

        x = tuple(x)

        return x


class RecurrentCTCEstimator(nn.Module):
    ''' Recurrent layer(s) on unpooled features followed by linear layer to
    project to number of classes.

    NOTE: num_classes is the number of classes + 1 to account for the blank
    class, when used for CTC loss.

    NOTE: Recurrent layer(s) implemented with batch_size first.

    '''
    def __init__(
            self,
            input_size: int,
            hidden_size: int,
            num_classes: int,
            num_layers: int = 1,
            bias: bool = False,
            dropout: float = 0.0,
            bidirectional: bool = True,
            proj_size: int = 0,
            layer_type: str = 'gru',
            log_softmax: bool = False,
            ):
        super().__init__()

        if layer_type.lower() == 'gru':
            self.recurrent = nn.GRU(
                input_size, hidden_size, num_layers,
                bias=bias,
                batch_first=True,
                dropout=dropout,
                bidirectional=bidirectional,
                )
            recurrent_out = hidden_size
        elif layer_type.lower() == 'lstm':
            self.recurrent = nn.LSTM(
                input_size, hidden_size, num_layers,
                bias=bias,
                batch_first=True,
                dropout=dropout,
                bidirectional=bidirectional,
                proj_size=proj_size,
                )
            recurrent_out = hidden_size if proj_size == 0 else proj_size
        else:
            raise ValueError(f'layer_type {layer_type} not supported!')

        recurrent_out = recurrent_out * 2 if bidirectional else recurrent_out
        self.input_size = input_size

        self.dropout = nn.Dropout(dropout)
        self.fc_layer = nn.Linear(recurrent_out, num_classes)
        self.log_softmax = log_softmax

    def forward(self, out): # pylint: disable=C0116
        batch_size = out.shape[0]
        out = out.permute(0, 3, 2, 1)
        out = out.reshape(batch_size, -1, self.input_size)
        out, _ = self.recurrent(out)
        out = self.dropout(out)
        out = self.fc_layer(out)

        if self.log_softmax:
            out = nn.functional.log_softmax(out, dim=-1)

        return out


class TransformerDecoder(nn.Module):
    ''' Decode sequence, such as features of a ViT, to a sequence using
    transformer architecture.

    Based on https://pytorch.org/tutorials/beginner/translation_transformer.html
    '''
    def __init__(
            self,
            num_decoder_layers: int,
            emb_size: int,
            nhead: int,
            vocab_size: int,
            dim_feedforward: int = 512,
            dropout: float = 0.1,
            ):
        super().__init__()

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=emb_size,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            )

        self.token_emb = TokenEmbedding(vocab_size, emb_size)
        self.positional_encoding = PositionalEncoding(emb_size, dropout=dropout)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_decoder_layers)
        self.head = nn.Linear(emb_size, vocab_size)

    def forward_features( # pylint: disable=C0116
            self,
            memory: Tensor, # i.e., encoded image
            target: Tensor,
            target_mask: Tensor,
            target_padding_mask: Tensor,
            ):
        memory = memory.permute(1, 0, 2) # (B, Seq[target], Features) -> (Seq[target], B, Features)
        target = target.permute(1, 0) # (B, Seq[target]) -> (Seq[target], B)

        target_emb = self.positional_encoding(self.token_emb(target)) # (Seq[target], B, Features)
        decoder_out = self.decoder(
            tgt=target_emb,
            memory=memory,
            tgt_mask=target_mask,
            memory_mask=None,
            tgt_key_padding_mask=target_padding_mask,
            ) # (Seq[target], B, Features)

        return decoder_out.permute(1, 0, 2) # (B, Seq[target], Features)

    def forward( # pylint: disable=C0116
            self,
            memory: Tensor,
            target: Tensor,
            target_mask: Tensor,
            target_padding_mask: Tensor,
            ):
        out = self.forward_features(memory, target, target_mask, target_padding_mask) # (Seq[target], B, Features)
        out = self.head(out) # (B, Seq[target], vocab_size)

        return out
