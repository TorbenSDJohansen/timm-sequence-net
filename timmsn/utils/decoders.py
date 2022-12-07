# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


from functools import partial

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
        ) -> (Tensor, Tensor):
    """
    Generate prediction of sequence from image using greedy decoding. Model
    must include methods encode and decode, e.g., seq2seq model.

    If input has batch size 1, break at first `end_symbol`. If batch size > 1,
    continue to `max_len`, then replace all values after first `end_symbol`
    with `pad_idx`.

    Parameters
    ----------
    model : nn.Module
        Neural network with encode and decode methods, e.g., seq2seq model.
    image : Tensor
        Input image of shape [B, 3, WIDTH, HEIGHT], i.e. with batch size B.
    max_len : int
        Maximum length of sequence, i.e., predict at most max_len tokens,
        where this includes BoS token.
    start_symbol : int
        Token used for BoS.
    end_symbol : int
        Token used for EoS.
    pad_sequences : bool
        Whether to pad all sequences to length `max_len`, only relevant when
        batch size is 1.
    pad_idx : int
        Value to use for padding when `pad_sequences` is True or when batch
        size > 1.

    Returns
    -------
    seq: Tensor
        Decoded sequence from image of shape [B, LENGTH <= `max_len`].
    prob_seq: Tensor
        Probability for each element of `seq`, same shape as `seq`.

    """
    memory = model.encode(image)
    batch_size = image.size(0)

    # Initialize sequence by placing BoS symbol.
    seq = torch.ones(batch_size, 1).fill_(start_symbol).type(torch.long).cuda() # pylint: disable=E1101
    prob_seq = torch.ones(batch_size, 1).fill_(1.0).type(torch.long).cuda() # pylint: disable=E1101

    for _ in range(max_len - 1):
        target_mask = generate_square_subsequent_mask(seq.shape[1], 'cuda').type(torch.bool) # pylint: disable=E1101

        out = model.decode(
            memory=memory,
            target=seq,
            target_mask=target_mask,
            target_padding_mask=None,
            )[:, -1:, :] # Only use the prediction for the next token in seq

        next_token = torch.argmax(out, dim=2).detach() # pylint: disable=E1101
        next_prob = torch.max(nn.functional.softmax(out, dim=2), dim=2)[0].detach() # pylint: disable=E1101

        # Extend sequence by adding prediction of next token.
        seq = torch.cat([seq, next_token], dim=1) # pylint: disable=E1101
        prob_seq = torch.cat([prob_seq, next_prob], dim=1) # pylint: disable=E1101

        if batch_size == 1 and next_token == end_symbol:
            # If batch size 1, break early once an end_symbol encountered
            break

    if batch_size == 1 and pad_sequences and seq.shape[1] < max_len:
        # If batch size 1 decoding, early break enabled, and padding needed to
        # acheive uniform sequence length
        assert pad_idx is not None, 'need to provide value to use for padding'
        diff = max_len - seq.shape[1]
        seq = torch.cat([seq, torch.ones(1, diff).fill_(pad_idx).type(torch.long).cuda()], dim=1) # pylint: disable=E1101
        prob_seq = torch.cat([prob_seq, torch.ones(1, diff).fill_(1.0).type(torch.long).cuda()], dim=1) # pylint: disable=E1101

    if batch_size > 1:
        assert pad_idx is not None, 'need to provide value to use for padding'
        earliest_end_symbol = (seq == end_symbol).long().argmax(dim=1)

        for i in range(batch_size):
            if earliest_end_symbol[i] == 0 or (earliest_end_symbol[i] + 1) == max_len:
                # When no EOS in seq, or when the symbol is the last element,
                # nothing needs to be replaced with pad value.
                continue

            seq[i, (earliest_end_symbol[i] + 1):] = pad_idx
            prob_seq[i, (earliest_end_symbol[i] + 1):] = 1.0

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
        ) -> (Tensor, Tensor):
    """
    Generate prediction of sequence from image using beam search decoding.
    Model must include methods encode and decode, e.g., seq2seq model.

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
    beam_size : int
        Size of beam search, i.e. how many sequences to keep/consider.
    pad_sequences : bool
        Whether to pad all sequences to length `max_len.
    pad_idx : int
        Value to use for padding when `pad_sequences` is True.

    Returns
    -------
    seq: Tensor
        Decoded sequence from image of shape [1, LENGTH <= `max_len`].
    prob_seq: Tensor
        Probability for each element of `seq`.

    """
    assert image.size(0) == 1, 'beam search decoding requires batch size 1'

    memory = model.encode(image) # [1, SeqLen, NumFeatures]
    memory = memory.repeat(beam_size, 1, 1) # [beam_size, SeqLen, NumFeatures]

    # Initialize sequences by placing BoS symbols (one for each beam).
    seq = torch.ones(beam_size, 1).fill_(start_symbol).type(torch.long).cuda() # pylint: disable=E1101
    prob_seq = torch.ones(beam_size, 1).fill_(1.0).type(torch.long).cuda() # pylint: disable=E1101

    # Keep track of sequence scores
    seq_scores = torch.ones(beam_size).to(torch.float32).to('cuda') # pylint: disable=E1101

    # As sequences are finished, reduce the remaining beam size and work on
    # only sequences not yet finished
    completed_seqs = []
    completed_seqs_prob = []
    completed_seqs_scores = []

    for i in range(max_len - 1):
        target_mask = generate_square_subsequent_mask(seq.shape[1], 'cuda').type(torch.bool) # pylint: disable=E1101

        out = model.decode(
            memory=memory,
            target=seq,
            target_mask=target_mask,
            target_padding_mask=None,
            )[:, -1, :] # Only use the prediction for the next token in seq

        scores = nn.functional.log_softmax(out, dim=1).detach() # [beam_size, LexSize]
        scores = seq_scores.unsqueeze(1).expand_as(scores) + scores

        if i == 0:
            # Since first iteration, all `beam_size` elements of `scores` are
            # identical, and so to not pick the same next token no matter what
            # we only look at the first element of `scores` to select our next
            # candidates
            seq_scores, propositions = torch.topk(scores[0], k=beam_size) # pylint: disable=E1101
        else:
            # Since no longer the first iteration, pick jointly from all
            # possible combinations by viewing `scores` as one long vector
            # rather than a tensor of shape [beam_size, LexSize]
            seq_scores, propositions = torch.topk(scores.view(-1), k=beam_size) # pylint: disable=E1101

        # To get proper indices of propositions we then need to map back by
        # modular division using vocabulary size. Note that this does nothing
        # in the case when i == 0 as all the propositions will be less than
        # the vocabulary size
        next_tokens = propositions % out.size(-1)

        # We also need to keep track of which sequences are to be extended,
        # here done by integer division to find which sequences the new
        # propositions come from
        extended_seqs = torch.div(propositions, out.size(-1), rounding_mode='floor') # pylint: disable=E1101

        # Use the new tokens combined with information on which of the current
        # sequences should be extended to build new sequences
        seq = torch.cat([seq[extended_seqs], next_tokens.unsqueeze(1)], dim=1) # pylint: disable=E1101

        new_probs = nn.functional.softmax(out, dim=1).detach().view(-1)[propositions]
        prob_seq = torch.cat([prob_seq[extended_seqs], new_probs.unsqueeze(1)], dim=1) # pylint: disable=E1101

        # True/False mask for new completed sequences
        mask_new_completions = (seq[:, -1] == end_symbol)

        completed_seqs.extend(list(seq[mask_new_completions]))
        completed_seqs_prob.extend(list(prob_seq[mask_new_completions]))
        completed_seqs_scores.extend(list(seq_scores[mask_new_completions]))

        # Reduce `beam_size` and end iteration if no remaining beams.
        beam_size -= mask_new_completions.sum().item()

        if beam_size == 0:
            break # All sequences reached `end_symbol`

        # For all new completed sequences stop iteration
        memory = memory[~mask_new_completions]
        seq = seq[~mask_new_completions]
        prob_seq = prob_seq[~mask_new_completions]
        seq_scores = seq_scores[~mask_new_completions]

    # TODO how to select which of the completed sequences is best? Each new add
    # can only descrease the value, and thus longer sequences are punished more
    # than shorter ones. Somehow incorporate length of sequence in compaison?
    # Currently not included
    best_seq = completed_seqs_scores.index(max(completed_seqs_scores))
    seq = completed_seqs[best_seq].unsqueeze(0)
    prob_seq = completed_seqs_prob[best_seq].unsqueeze(0)

    if pad_sequences and seq.shape[1] < max_len:
        assert pad_idx is not None, 'need to provide value to use for padding'
        diff = max_len - seq.shape[1]
        seq = torch.cat([seq, torch.ones(1, diff).fill_(pad_idx).type(torch.long).cuda()], dim=1) # pylint: disable=E1101
        prob_seq = torch.cat([prob_seq, torch.ones(1, diff).fill_(1.0).type(torch.long).cuda()], dim=1) # pylint: disable=E1101

    return seq, prob_seq # TODO potentially add option to return topk seqs


class DecoderFactory:
    ''' Constructs a decoder needing only a model and an image for a forward
    pass, by previously using `partial` on a decoder function and passing in
    all other arguments that way; as they all stay constant between passes.
    Note model most likely also does, but handled this way for consistency
    decoding and other predict functions.

    Parameters
    ----------
    decoder_type : str
        Decoder type, such as greedy or beam.
    max_len : int
        Maximum length of sequence, i.e., predict at most max_len tokens,
        where this includes BoS token.
    start_symbol : int
        Token used fo BoS.
    end_symbol : int
        Token used for EoS.
    beam_size : int
        Size of beam search, i.e. how many sequences to keep/consider.
    pad_sequences : bool
        Whether to pad all sequences to length `max_len.
    pad_idx : int
        Value to use for padding when `pad_sequences` is True.

    '''
    _decoders = {
        'greedy': greedy_decode,
        'beam': beam_search_decode,
        }
    def __init__(
            self,
            decoder_type: str,
            max_len: int,
            start_symbol: int,
            end_symbol: int,
            beam_size: int = None,
            pad_sequences: bool = False,
            pad_idx: int = None,
            ):
        assert decoder_type in self._decoders, f'{decoder_type} must be one of {self._decoders.keys()}'

        self.kwargs = {
            'max_len': max_len,
            'start_symbol': start_symbol,
            'end_symbol': end_symbol,
            'pad_sequences': pad_sequences,
            'pad_idx': pad_idx,
            }

        if decoder_type == 'beam':
            self.kwargs['beam_size'] = beam_size

        self.decoder = partial(self._decoders[decoder_type], **self.kwargs)

    def __call__(self, model: nn.Module, image: Tensor) -> (Tensor, Tensor):
        return self.decoder(model=model, image=image)
