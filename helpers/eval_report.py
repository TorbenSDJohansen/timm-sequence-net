# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

Make a small "report" based on directory of evaluation output.

Evaluation images are allowed to differ between models, but be aware that in
most cases this is likely not intended to be the case. Make sure to check if in
doubt.

Optionally saves the statistics.

"""


import os
import argparse

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('dir', type=str, help='Directory with output folders.')
    parser.add_argument('--fn-stats', type=str, default=None, help='If specified, name of .csv with report')

    args = parser.parse_args()

    return args


def _get_stats(subset: pd.DataFrame):
    nb_obs = len(subset)
    acc = subset.mean() * 100

    return pd.DataFrame({
        'Accuracy': [acc],
        'Observations': [nb_obs],
        })


def get_stats(directory):
    folders = os.listdir(directory)
    folders = [x for x in folders if os.path.isdir(os.path.join(directory, x))]

    preds = []

    for folder in folders:
        fn_pred = os.path.join(directory, folder, 'preds.csv')

        if not os.path.isfile(fn_pred):
            continue

        pred = pd.read_csv(fn_pred, keep_default_na=False)
        pred['Model'] = folder

        preds.append(pred)

    preds = pd.concat(preds)
    preds['c'] = preds['pred'] == preds['label']

    stats = preds.groupby('Model')['c'].apply(_get_stats).reset_index()
    stats = stats.drop(columns='level_1')
    stats = stats.sort_values('Accuracy')

    return stats


def main():
    args = parse_args()

    stats = get_stats(args.dir)
    print(stats)

    if args.fn_stats is not None:
        stats.to_csv(args.fn_stats, index=False)


if __name__ == '__main__':
    main()
