# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

"""


import random
import string

from typing import Callable, List, Tuple, Union

try:
    from timm.data.parsers.parser import Parser
except ModuleNotFoundError: # for newer versions of timm
    from timm.data.readers.reader import Reader as Parser

from .parser_sequence_net import setup_formatter


class SynthParser(Parser):
    def __init__(
            self,
            nb_samples: int,
            label_to_target: Callable,
            alphabet: List[str],
            max_seq_len: int,
            # Instead of alphabet, could add option to provide vocabulary
            ):
        super().__init__()
        self.nb_samples = nb_samples
        self.label_to_target = label_to_target
        self.alphabet = alphabet
        self.max_seq_len = max_seq_len

    @property
    def files(self): # Need attribute "files" (or "samples") for eval
        return [''] * self.nb_samples

    def generate_label(self):
        seq_len = random.randint(1, self.max_seq_len)
        seq = ''.join(random.choices(self.alphabet, k=seq_len))

        # impossible to "read" whitespace before/after seq and multiple in a row
        seq = ' '.join(seq.split())

        return seq

    def __getitem__(self, index):
        if index < 0 or index >= self.nb_samples:
            raise IndexError(f'index {index} out of range [0, {len(self) - 1}]')

        return self.generate_label()

    def __len__(self):
        return self.nb_samples


def get_default_label_constructor_args() -> Tuple[List[str], int]:
    alphabet = string.ascii_lowercase
    alphabet += 'æøå'
    alphabet += ' ,.'
    alphabet = list(alphabet)

    max_seq_len = 20

    return alphabet, max_seq_len


def setup_synthetic_parser(
        purpose: str,
        formatter_name: str,
        dataset: str = '',
        num_classes: Union[List[int], None] = None,
        verbose: int = 0,
        formatter_kwargs: Union[List[str], None] = None,
        **kwargs, # pylint: disable=W0613
        ):
    dataset_args = dataset.split('-')[1:]

    try:
        nb_samples = int(dataset_args[-1])
    except ValueError:
        if verbose == 0:
            print('Not specified number of samples per epoch. Using defaults.')

        nb_samples = 500_000 if purpose == 'train' else 1000

    if verbose == 0:
        print(f'Setting up synthetic dataset {dataset}. Samples per epoch: {nb_samples}')

    transform_label, clean_pred, _num_classes = setup_formatter(
        formatter_name=formatter_name,
        formatter_kwargs=formatter_kwargs,
        verbose=verbose,
        )

    if purpose not in {'train', 'test', 'predict'}:
        raise ValueError('purpose must be train, test, or predict, got {purpose}')

    if num_classes is None:
        num_classes = _num_classes
        if verbose == 0:
            print(f'`--num-classes` not specified. Using formatter default: {_num_classes}')

    alphabet, max_seq_len = get_default_label_constructor_args()

    parser = SynthParser(
        nb_samples=nb_samples,
        label_to_target=transform_label,
        alphabet=alphabet,
        max_seq_len=max_seq_len,
        )

    if purpose == 'train':
        parser_eval = SynthParser(
            nb_samples=max(1000, min(50_000, int(0.1 * len(parser)))), # in interval [1000, 50000]
            label_to_target=transform_label,
            alphabet=alphabet,
            max_seq_len=max_seq_len,
            )
    else:
        parser_eval = None

    return parser, parser_eval, clean_pred, num_classes
