# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


from torch import nn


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

    def forward(self, x):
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

    def forward(self, out):
        batch_size = out.shape[0]
        out = out.permute(0, 3, 2, 1)
        out = out.reshape(batch_size, -1, self.input_size)
        out, _ = self.recurrent(out)
        out = self.dropout(out)
        out = self.fc_layer(out)

        if self.log_softmax:
            out = nn.functional.log_softmax(out, dim=-1)

        return out
