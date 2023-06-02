# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


import os
import argparse

import yaml

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--files', type=str, nargs='+')
    parser.add_argument('--fn-comparison', type=str, default=None, help='If specified, name of .csv comparison')

    args = parser.parse_args()

    return args


def load(fname: str) -> dict:
    with open(fname, 'r') as f:
        cfg = yaml.safe_load(f)

    return cfg


def create_colnames(arg_files, current_pos=-2):
    colnames = [os.path.sep.join(x.split(os.path.sep)[current_pos:-1]) for x in arg_files]

    if not len(colnames) == len(set(colnames)):
        # Give up to avoid long/infinite recursion on almost identical names
        if current_pos < -5:
            # In those cases add also the filename
            return [os.path.sep.join(x.split(os.path.sep)[current_pos:]) for x in arg_files]

        return create_colnames(arg_files, current_pos=current_pos - 1)

    return colnames


def main():
    args = parse_args()

    arg_files = args.files
    fn_comparison = args.fn_comparison

    cfgs = [load(x) for x in arg_files]

    keyset = set()

    for cfg in cfgs:
        keyset = keyset.union(cfg.keys())

    args = {}

    for key in keyset:
        args[key] = [cfg.get(key, None) for cfg in cfgs]

    args = pd.DataFrame(args).T

    if len(arg_files) != len(set(arg_files)):
        raise ValueError('same arg file specified multiple times: {arg_files}')

    colnames = create_colnames(arg_files)

    args.columns = colnames

    # Find args where there is at least one difference
    args['diff'] = False

    for col in colnames[1:]:
        new_mask = (args[colnames[0]] != args[col]) & ~(args[colnames[0]].isnull() & args[col].isnull())
        args['diff'] = args['diff'] | new_mask

    diff = args[args['diff']].drop(columns='diff').sort_index()

    # Rows "experiment" and "output" not informative as already in column names
    diff = diff[~diff.index.isin(['experiment', 'output'])]

    if fn_comparison is not None:
        diff.to_csv(fn_comparison, index=False)
    else:
        print(diff)


if __name__ == '__main__':
    main()

