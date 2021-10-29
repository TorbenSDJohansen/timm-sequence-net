# -*- coding: utf-8 -*-
"""
Created on Wed Oct 27 09:25:09 2021

@author: sa-tsdj

Convenience functions to set up custom parsers, such as for `bdatasets`.
"""


from timmsn.data.parsers import ParserSequenceNetv2, ParserSequenceNetPredict
from timmsn.utils import prepare_labels, prepare_fnames

try:
    import bdatasets
except ImportError:
    bdatasets = None


def _setup_bdatasets_train_eval_parsers(args, data_info: dict, dataset: str):
    labels_raw_train = prepare_labels(
        cells=data_info['cells'],
        root_labels=data_info['root_labels'],
        root_images=data_info['root_images'],
        )

    bdataset_evalset = args.bdatasets_evalset
    if bdataset_evalset == 'test':
        parser_train = ParserSequenceNetv2.constructor(
            labels_raw=labels_raw_train,
            transform_to_label=data_info['transform_label'],
            )
        data_info_test = bdatasets.create_dataset(dataset, 'test')
        parser_eval = _setup_bdatasets_test_parser(data_info_test)
    elif bdataset_evalset.startswith('train-split-'):
        parser_train, parser_eval = ParserSequenceNetv2.constructor(
            labels_raw=labels_raw_train,
            transform_to_label=data_info['transform_label'],
            split=float(bdataset_evalset[12:]),
            )
    else:
        raise Exception

    return parser_train, parser_eval


def _setup_bdatasets_test_parser(data_info: dict):
    labels_raw_test = prepare_labels(
        cells=data_info['cells'],
        root_labels=data_info['root_labels'],
        root_images=data_info['root_images'],
        )

    parser_test = ParserSequenceNetv2.constructor(
        labels_raw=labels_raw_test,
        transform_to_label=data_info['transform_label'],
        )

    return parser_test


def _setup_bdatasets_predict_parser(data_info: dict):
    files = prepare_fnames(
        cells=data_info['cells'],
        root_images=data_info['root_images'],
        filetypes=('jpg', 'png'),
        )

    parser_predict = ParserSequenceNetPredict(files)

    return parser_predict


def setup_bdatasets_parser(args, purpose: str, split: str = None):
    """
    Set up `bdatasets` parser(s) - two in the case of training, where an eval
    parser is also returned.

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
    parser(s) : Instance of ParserSequenceNetv2 (possible two instances)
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

    print(f'Setting up `bdataset` dataset "{dataset}". Split: "{split}".')
    data_info = bdatasets.create_dataset(dataset, split)

    if args.num_classes is None:
        args.num_classes = data_info['num_classes']
        print(f'`--num-classes` not specified. Using dataset default: {args.num_classes}')

    if purpose == 'train':
        return (*_setup_bdatasets_train_eval_parsers(args, data_info, dataset), data_info['clean_pred'])
    if purpose == 'test':
        return _setup_bdatasets_test_parser(data_info), data_info['clean_pred']
    if purpose == 'predict':
        return _setup_bdatasets_predict_parser(data_info), data_info['clean_pred']

    raise Exception
