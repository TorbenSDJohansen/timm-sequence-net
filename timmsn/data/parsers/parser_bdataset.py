# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

Depreceated bdataset-style parsers. They require an installation of bdataset,
which is no longer supported and not something I plan to support in the future.

"""


import warnings

from typing import Union, List

from .parser_sequence_net import (
    _setup_sqnet_train_eval_parsers,
    _setup_sqnet_test_parser,
    _setup_sqnet_predict_parser
    )

try:
    import bdatasets
except ImportError:
    bdatasets = None


def _setup_bdatasets_formatter(
        formatter_name: str,
        formatter_kwargs: Union[List[str], None],
        verbose: int,
        ):
    kwargs = {}

    if formatter_kwargs is not None:
        if verbose == 0:
            print(f'Formatter kwargs provided: {formatter_kwargs}.')

        for kwarg in formatter_kwargs.split(':'):
            key, val = ''.join([x for x in kwarg if x != ' ']).lower().split('=')

            assert key not in kwargs.keys()
            kwargs[key] = val

        if verbose == 0:
            print(f'Formatted formatter kwargs: {kwargs}.')

    formatter = bdatasets.formatters.create_formatter(
        formatter_name, **kwargs,
        )

    return formatter.transform_label, formatter.clean_pred, formatter.num_classes


def setup_bdatasets_parser(
        purpose: str,
        dataset: Union[str, List[str]],
        data_dir: str,
        formatter_name: str,
        evalset: str = 'test',
        num_classes: Union[List[int], None] = None,
        split: Union[str, None] = None,
        verbose: int = 0,
        formatter_kwargs: Union[List[str], None] = None,
        ):
    """
    Set up `bdatasets` parser(s) - two in the case of training, where an eval
    parser is also returned.

    Also set up formatter (both transform_label and clean_pred). If not
    provided as argument, use default from dataset. Further, if num_classes not
    specified, use formatter default.

    Parameters
    ----------
    purpose : str
        The purpuse of the parser(s), one of train, test, predict.
    split : str, optional
        The `bdataset` split, one of train, test, predict. This adds the option
        to, e.g., test on the train dataset. The default is None, in which case
        purpose is used.

    Returns
    -------
    parser : Instance of ParserSequenceNet
        The parser for creating the dataset loader.
    optional second parser : Instance of ParserSequenceNet or None
        The optional second parser (used when training) or None.
    clean_pred : FunctionType
        Function to map formatted labels back to original format.
    num_classes : List[int]
        Number of classes for each element in sequence.

    """
    warning_str = '''
    Use of bdataset is no longer supported and will be removed in a future
    version. The bdataset library is no longer updated and there are no plans
    to update it in the future.
    '''
    warning_str = ' '.join(warning_str.split('\n')).strip()
    warning_str = ' '.join(warning_str.split())
    warnings.warn(warning_str, DeprecationWarning)

    dataset = dataset[10:]
    split = purpose if split is None else split

    assert bdatasets is not None, '`bdatasets` not installed!'
    assert {purpose, split}.issubset({'train', 'test', 'predict'})
    assert not (purpose != 'predict' and split == 'predict'), f'cannot use predict dataset without labels to {purpose}'
    assert dataset in bdatasets.list_datasets(), f'requested non-existent dataset "{dataset}". Available: {bdatasets.list_datasets()}'

    if verbose == 0:
        print(f'Setting up `bdataset` dataset "{dataset}". Split: "{split}".')

    data_info = bdatasets.create_dataset(dataset, split, data_dir)

    if formatter_name is not None:
        data_info['transform_label'], data_info['clean_pred'], _num_classes = _setup_bdatasets_formatter(
            formatter_name=formatter_name,
            formatter_kwargs=formatter_kwargs,
            verbose=verbose,
            )
    else:
        if verbose == 0:
            print('`--formatter` not specified. Using dataset default.')
        _num_classes = data_info['num_classes']

    if num_classes is None:
        num_classes = _num_classes
        if verbose == 0:
            print(f'`--num-classes` not specified. Using formatter or dataset default: {_num_classes}')

    parser_eval = None
    if purpose == 'train':
        data_info_test = bdatasets.create_dataset(dataset, 'test')
        parser, parser_eval = _setup_sqnet_train_eval_parsers(
            data_info=data_info,
            evalset=evalset,
            verbose=verbose,
            data_info_test=data_info_test,
            )
    elif purpose == 'test':
        parser = _setup_sqnet_test_parser(data_info_test, verbose)
    elif purpose == 'predict':
        parser = _setup_sqnet_predict_parser(data_info)

    return parser, parser_eval, data_info['clean_pred'], num_classes
