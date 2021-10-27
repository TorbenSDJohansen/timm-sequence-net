# -*- coding: utf-8 -*-
"""
Created on Wed Oct 27 09:25:09 2021

@author: sa-tsdj

Convenience functions to set up custom parsers, such as for `bdatasets`.
"""


from timmsn.data.parsers import ParserSequenceNetv2
from timmsn.utils import prepare_labels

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
    raise NotImplementedError


def setup_bdatasets_parser(args, mode: str):
    dataset = args.dataset[10:]

    assert bdatasets is not None, '`bdatasets` not installed!'
    assert mode in {'train', 'test', 'predict'}
    assert dataset in bdatasets.list_datasets(), f'requested non-existent dataset "{dataset}". Available: {bdatasets.list_datasets()}'

    print(f'Setting up `bdataset` dataset {dataset}!')
    data_info = bdatasets.create_dataset(dataset, mode)

    if args.num_classes is None:
        args.num_classes = data_info['num_classes']
        print(f'`--num-classes` not specified. Using dataset default: {args.num_classes}')

    if mode == 'train':
        return (*_setup_bdatasets_train_eval_parsers(args, data_info, dataset), data_info['clean_pred'])
    if mode == 'test':
        return _setup_bdatasets_test_parser(data_info), data_info['clean_pred']
    if mode == 'predict':
        return _setup_bdatasets_predict_parser(data_info), data_info['clean_pred']

    raise Exception
