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


def beam_search_decode(
        model: nn.Module,
        image: Tensor,
        max_len: int,
        start_symbol: int,
        end_symbol: int,
        beam_size: int,
        pad_sequences: bool = False,
        pad_idx: int = None,
        ) -> Tensor:
    memory = model.encode(image) # [1, SeqLen, NumFeatures]
    memory = memory.repeat(beam_size, 1, 1) # [beam_size, SeqLen, NumFeatures]

    # Initialize sequences by placing BoS symbols (one for each beam).
    seq = torch.ones(beam_size, 1).fill_(start_symbol).type(torch.long).cuda() # pylint: disable=E1101
    prob_seq = torch.ones(beam_size, 1).fill_(1.0).type(torch.long).cuda() # pylint: disable=E1101

    # Keep track of sequence scores
    seq_scores = torch.ones(beam_size).to(torch.float32).to('cuda')

    # As sequences are finished, reduce the remaining beam size and work on
    # only sequences not yet finished
    remaining_beam_size = beam_size
    completed_seqs = []
    completed_seqs_scores = []
    
    # TODO how to compare a completed sequence against one still in progress?
    # Current sum method is not likely to lead to proper comparison

    for i in range(max_len - 1):
        target_mask = generate_square_subsequent_mask(seq.shape[1], 'cuda').type(torch.bool) # pylint: disable=E1101

        out = model.decode(
            memory=memory,
            target=seq,
            target_mask=target_mask,
            target_padding_mask=None,
            )[:, -1, :] # Only use the prediction for the next token in seq

        # TODO log_softmax or softmax here? Probably need log to proper use of
        # summation later on when updated seq_scores
        scores = torch.nn.functional.log_softmax(out, dim=1).detach() # [beam_size, LexSize]
        scores = seq_scores.unsqueeze(1).expand_as(scores) + scores

        if i == 0:
            # Since first iteration, all `beam_size` elements of `scores` are
            # identical, and so to not pick the same next token no matter what
            # we only look at the first element of `scores` to select our next
            # candidates
            seq_scores, propositions = torch.topk(scores[0], k=beam_size)
        else:
            # Since no longer the first iteration, pick jointly from all
            # possible combinations by viewing `scores` as one long vector
            # rather than a tensor of shape [beam_size, LexSize]
            seq_scores, propositions = torch.topk(scores.view(-1), k=beam_size)

        # To get proper indices of propositions we then need to map back by
        # modular division using vocabulary size, Note that this does nothing
        # in the case when i == 0 as all the propositions will be less than
        # the vocabulary size
        next_tokens = propositions % out.size(-1)

        # We also need to keep track of which sequences are to be extended,
        # here done by integer division to find which sequences the new
        # propositions come from
        extended_seqs = torch.div(propositions, out.size(-1), rounding_mode='floor')

        # Use the new tokens combined with information on which of the current
        # sequences should be extended to build new sequences
        seq = torch.cat([seq[extended_seqs], next_tokens.unsqueeze(1)], dim=1)
        
        new_probs = torch.nn.functional.softmax(out, dim=1).detach().view(-1)[propositions]
        prob_seq = torch.cat([prob_seq[extended_seqs], new_probs.unsqueeze(1)], dim=1)

        completed_seqs.extend([x for i, x in enumerate(seq) if next_tokens[i] == end_symbol])
        print(f'{i} \n {completed_seqs}')
        remaining_seqs = 


    # TODO currently not keeping track of when to stop iteration on each seq
    # which means we keep extended sequences even after an EOS_IDX has been
    # places

    # TODO pad here, see greedy_decode for impl


    raise NotImplementedError
