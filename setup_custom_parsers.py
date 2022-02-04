# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

Convenience functions to set up custom parsers, such as for `bdatasets`.

Also allows choosing formatter as part of the argparser.

Finally uses dataset defaults formatter and number of classes if not provided.
"""


import os

from timmsn.data.parsers import ParserSequenceNet, ParserSequenceNetPredict
from timmsn.utils import prepare_labels, prepare_fnames

try:
    import bdatasets
except ImportError:
    bdatasets = None


def _setup_bdatasets_formatter(args):
    kwargs = {}

    if args.bdatasets_formatter_kwargs is not None:
        if args.local_rank == 0:
            print(f'Formatter kwargs provided: {args.bdatasets_formatter_kwargs}.')

        for kwarg in args.bdatasets_formatter_kwargs.split(':'):
            key, val = ''.join([x for x in kwarg if x != ' ']).lower().split('=')

            assert key not in kwargs.keys()
            kwargs[key] = val

        if args.local_rank == 0:
            print(f'Formatted formatter kwargs: {kwargs}.')

    formatter = bdatasets.formatters.create_formatter(
        args.bdatasets_formatter, **kwargs,
        )

    return formatter.transform_label, formatter.clean_pred, formatter.num_classes


def _setup_sqnet_train_eval_parsers(args, data_info: dict, data_info_test: str = None):
    labels_raw_train = prepare_labels(
        cells=data_info['cells'],
        root_labels=data_info['root_labels'],
        root_images=data_info['root_images'],
        )

    if args.evalset == 'test':
        assert data_info_test is not None

        if args.local_rank == 0:
            print('Using test set for evaluation during training.')

        parser_train = ParserSequenceNet.constructor(
            args=args,
            labels_raw=labels_raw_train,
            transform_to_label=data_info['transform_label'],
            )
        parser_eval = _setup_sqnet_test_parser(args, data_info_test)
    elif args.evalset.startswith('train-split-'):
        if args.local_rank == 0:
            print('Using a training split for evaluation during training.')

        parser_train, parser_eval = ParserSequenceNet.constructor(
            args=args,
            labels_raw=labels_raw_train,
            transform_to_label=data_info['transform_label'],
            split=float(args.evalset[12:]),
            )
    else:
        raise Exception

    return parser_train, parser_eval


def _setup_sqnet_test_parser(args, data_info: dict):
    labels_raw_test = prepare_labels(
        cells=data_info['cells'],
        root_labels=data_info['root_labels'],
        root_images=data_info['root_images'],
        )

    parser_test = ParserSequenceNet.constructor(
        args=args,
        labels_raw=labels_raw_test,
        transform_to_label=data_info['transform_label'],
        )

    return parser_test


def _setup_sqnet_predict_parser(data_info: dict, filetypes=('jpg', 'png')):
    files = prepare_fnames(
        cells=data_info['cells'],
        root_images=data_info['root_images'],
        filetypes=filetypes,
        )

    parser_predict = ParserSequenceNetPredict(files)

    return parser_predict


def setup_bdatasets_parser(args, purpose: str, split: str = None):
    """
    Set up `bdatasets` parser(s) - two in the case of training, where an eval
    parser is also returned.

    Also set up formatter (both transform_label and clean_pred). If not
    provided as argument, use default from dataset.

    Parameters
    ----------
    args : Namespace
        Namespace with settings arg argparse.
    purpose : str
        The purpuse of the parser(s), one of train, test, predict.
    mode : str, optional
        The `bdataset` split, one of train, test, predict. This adds the option
        to, e.g., test on the train dataset. The default is None, in which case
        purpose is used.

    Raises
    ------
    Exception
        Make pylint happy - should never get to this point.

    Returns
    -------
    parser(s) : Instance of ParserSequenceNet (possible two instances)
        The parser(s) for creating the dataset loader(s).
    clean_pred : FunctionType
        Function to map formatted labels back to original format.

    """
    dataset = args.dataset[10:]
    split = purpose if split is None else split

    assert bdatasets is not None, '`bdatasets` not installed!'
    assert {purpose, split}.issubset({'train', 'test', 'predict'})
    assert not (purpose != 'predict' and split == 'predict'), f'cannot use predict dataset without labels to {purpose}'
    assert dataset in bdatasets.list_datasets(), f'requested non-existent dataset "{dataset}". Available: {bdatasets.list_datasets()}'

    if args.local_rank == 0:
        print(f'Setting up `bdataset` dataset "{dataset}". Split: "{split}".')
    data_info = bdatasets.create_dataset(dataset, split, args.data_dir)

    if args.bdatasets_formatter is not None:
        data_info['transform_label'], data_info['clean_pred'], num_classes = _setup_bdatasets_formatter(args)
    else:
        if args.local_rank == 0:
            print('`--bdatasets-formatter` not specified. Using dataset default.')
        num_classes = data_info['num_classes']

    if args.num_classes is None:
        args.num_classes = num_classes
        if args.local_rank == 0:
            print(f'`--num-classes` not specified. Using formatter or dataset default: {num_classes}')

    if purpose == 'train':
        data_info_test = bdatasets.create_dataset(dataset, 'test', args.data_dir)
        return (*_setup_sqnet_train_eval_parsers(args, data_info, data_info_test), data_info['clean_pred'])
    if purpose == 'test':
        return _setup_sqnet_test_parser(args, data_info), data_info['clean_pred']
    if purpose == 'predict':
        return _setup_sqnet_predict_parser(data_info), data_info['clean_pred']

    raise Exception


def _locate_from_datadir(data_dir, split):
    root_labels = os.path.join(data_dir, 'labels', split)
    root_images = os.path.join(data_dir, 'minipics')

    cells_labels = os.listdir(root_labels)
    cells_images = os.listdir(root_images)

    cells = [y for x, y in zip(cells_labels, cells_images) if x[:len(y)] == y]
    assert len(cells) == len(cells_labels) == len(cells_images)

    return {'cells': cells, 'root_labels': root_labels, 'root_images': root_images}


def setup_sqnet_parser(args, purpose: str, split: str = None):
    """
    Set up sqnet-style parser(s) - two in the case of training, where an eval
    parser is also returned.

    Also set up formatter (both transform_label and clean_pred), relying on
    `bdatasets`.

    Parameters
    ----------
    args : Namespace
        Namespace with settings arg argparse.
    purpose : str
        The purpuse of the parser(s), one of train, test, predict.
    mode : str, optional
        The dataset split, one of train, test, predict. This adds the option
        to, e.g., test on the train dataset. The default is None, in which case
        purpose is used.

    Raises
    ------
    Exception
        Make pylint happy - should never get to this point.

    Returns
    -------
    parser(s) : Instance of ParserSequenceNet (possible two instances)
        The parser(s) for creating the dataset loader(s).
    clean_pred : FunctionType
        Function to map formatted labels back to original format.

    """
    split = purpose if split is None else split

    assert bdatasets is not None, '`bdatasets` not installed!'
    assert {purpose, split}.issubset({'train', 'test', 'predict'})
    assert not (purpose != 'predict' and split == 'predict'), f'cannot use predict dataset without labels to {purpose}'
    assert args.bdatasets_formatter is not None, 'must specify which formatter to use'

    if args.local_rank == 0:
        print(f'Setting up `SeqNet-style` dataset from "{args.data_dir}". Split: "{split}".')

    data_info = {}

    data_info['transform_label'], data_info['clean_pred'], num_classes = _setup_bdatasets_formatter(args)

    if args.num_classes is None:
        args.num_classes = num_classes
        if args.local_rank == 0:
            print(f'`--num-classes` not specified. Using formatter default: {num_classes}')

    data_info.update(_locate_from_datadir(args.data_dir, split))

    if purpose == 'train':
        data_info_test = data_info.copy()
        data_info_test.update(_locate_from_datadir(args.data_dir, 'test'))
        return (*_setup_sqnet_train_eval_parsers(args, data_info, data_info_test), data_info['clean_pred'])
    if purpose == 'test':
        return _setup_sqnet_test_parser(args, data_info), data_info['clean_pred']
    if purpose == 'predict':
        return _setup_sqnet_predict_parser(data_info), data_info['clean_pred']

    raise Exception
