# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

Update old format (timmsn < 0.2.3) state dict to be compatible with new format.

"""


import argparse
import os

from collections import OrderedDict

import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str)
    parser.add_argument('--output', type=str)
    parser.add_argument('--map-backwards', action='store_true', default=False)

    args = parser.parse_args()

    if not os.path.isfile(args.input):
        raise FileNotFoundError(f'--input {args.input} does not exists')

    if os.path.isfile(args.output):
        raise FileExistsError(f'--output {args.output} already exists')

    if not os.path.isdir(os.path.dirname(args.output)):
        raise NotADirectoryError(f'--output {args.output} does not refer to an existing directory')

    return args


def assert_is_old_format(state_dict: OrderedDict):
    keys = state_dict.keys()
    inner_model_keys = 0

    for key in keys:
        if key.startswith('feature_extractor.'):
            raise ValueError(f'supposed old style state-dict contains key {key} with new style "feature_extractor." start')

        if key.startswith('inner_model.'):
            inner_model_keys += 1

    if inner_model_keys == 0:
        raise ValueError('supposed old style state-dict contains no keys with old style "inner_model." start')


def assert_is_new_format(state_dict: OrderedDict):
    keys = state_dict.keys()
    feature_extractor_keys = 0

    for key in keys:
        if key.startswith('inner_model.'):
            raise ValueError(f'supposed new style state-dict contains key {key} with old style "inner_model." start')

        if key.startswith('feature_extractor.'):
            feature_extractor_keys += 1

    if feature_extractor_keys == 0:
        raise ValueError('supposed new style state-dict contains no keys with new style "feature_extractor." start')


def rename_key_old(new_style_key: str) -> str:
    if not new_style_key.startswith('feature_extractor.'):
        return new_style_key

    return new_style_key.replace('feature_extractor.', 'inner_model.')


def rename_key_new(old_style_key: str) -> str:
    if not old_style_key.startswith('inner_model.'):
        return old_style_key

    return old_style_key.replace('inner_model.', 'feature_extractor.')


def old_to_new(state_dict: OrderedDict):
    state_dict = OrderedDict((rename_key_new(k), v) for k, v in state_dict.items())

    return state_dict


def new_to_old(state_dict: OrderedDict):
    state_dict = OrderedDict((rename_key_old(k), v) for k, v in state_dict.items())

    return state_dict


def main():
    args = parse_args()

    input_state_dict = torch.load(args.input)

    if 'state_dict' in input_state_dict.keys():
        input_state_dict = input_state_dict['state_dict']

    if args.map_backwards:
        assert_is_new_format(input_state_dict)
        output_state_dict = new_to_old(input_state_dict)
        assert_is_old_format(output_state_dict)
    else:
        assert_is_old_format(input_state_dict)
        output_state_dict = old_to_new(input_state_dict)
        assert_is_new_format(output_state_dict)

    torch.save(output_state_dict, args.output)


if __name__ == '__main__':
    main()
