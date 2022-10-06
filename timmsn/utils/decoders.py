# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


import torch

from torch import nn, Tensor

from .masking import generate_square_subsequent_mask


def greedy_decode(
        model: nn.Module,
        image: Tensor,
        max_len: int,
        start_symbol: int,
        end_symbol: int,
        pad_sequences: bool = False,
        pad_idx: int = None,
        ) -> Tensor:
    """
    Generate prediction of sequence from image using greedy decoding. Model
    must include methods encode and decode, e.g., seq2seq model.

    Parameters
    ----------
    model : nn.Module
        Neural network with encode and decode methods, e.g., seq2seq model.
    image : Tensor
        Input image of shape [1, 3, WIDTH, HEIGHT], i.e. with batch dimension
        but with "batch size" 1.
    max_len : int
        Maximum length of sequence, i.e., predict at most max_len tokens,
        where this includes BoS token.
    start_symbol : int
        Token used fo BoS.
    end_symbol : int
        Token used for EoS.
    pad_sequences : bool
        Whether to pad all sequences to length `max_len.
    pad_idx : int
        Value to use for padding when `pad_seauences` is True.

    Returns
    -------
    Tensor
        Decoded sequence from image of shape [1, LENGTH <= `max_len`].

    """
    memory = model.encode(image)

    # Initialize sequence by placing BoS symbol.
    seq = torch.ones(1, 1).fill_(start_symbol).type(torch.long).cuda() # pylint: disable=E1101
    prob_seq = torch.ones(1, 1).fill_(1.0).type(torch.long).cuda() # pylint: disable=E1101

    for _ in range(max_len - 1):
        target_mask = generate_square_subsequent_mask(seq.shape[1], 'cuda').type(torch.bool) # pylint: disable=E1101

        out = model.decode(
            memory=memory,
            target=seq,
            target_mask=target_mask,
            target_padding_mask=None,
            )[:, -1:, :] # Only use the prediction for the next token in seq

        next_token = torch.argmax(out, dim=2).detach() # pylint: disable=E1101
        next_prob = torch.max(torch.nn.functional.softmax(out, dim=2), dim=2)[0].detach() # pylint: disable=E1101

        # Extend sequence by adding prediction of next token.
        seq = torch.cat([seq, next_token], dim=1) # pylint: disable=E1101
        prob_seq = torch.cat([prob_seq, next_prob], dim=1) # pylint: disable=E1101

        if next_token == end_symbol:
            break

    if pad_sequences and seq.shape[1] < max_len:
        assert pad_idx is not None, 'need to provide value to use for padding'
        diff = max_len - seq.shape[1]
        seq = torch.cat([seq, torch.ones(1, diff).fill_(pad_idx).type(torch.long).cuda()], dim=1) # pylint: disable=E1101
        prob_seq = torch.cat([prob_seq, torch.ones(1, diff).fill_(1.0).type(torch.long).cuda()], dim=1) # pylint: disable=E1101

    return seq, prob_seq
