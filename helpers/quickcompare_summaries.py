# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


import os
import argparse

from typing import List, Optional, Union

import numpy as np
import pandas as pd

from matplotlib import pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('dir', type=str, help='Directory with output folders.')
    parser.add_argument('--metrics', type=str, nargs='+', default=None, help='List of metrics to plot. First is used to produce tables.')
    parser.add_argument('--skip-first', type=int, default=10, help='Skip first X observations.')
    parser.add_argument('--up-to', type=int, default=None, help='Drop observations after X. If None, keep up to last observation.')
    parser.add_argument('--smoothing', type=Union[int, float], default=0.6, help='Smoothing. If float, for MA, if int, for window.')
    parser.add_argument('--include', type=str, nargs='+', default=None, help='Only include specified runs.')
    parser.add_argument('--exclude', type=str, nargs='+', default=None, help='Exclude specified runs.')

    args = parser.parse_args()

    return args


def _plot(
        metrics: List[str],
        runs: List[str],
        data: pd.DataFrame,
        skip_first: int,
        up_to: Union[int, None],
        ):
    for metric in metrics:
        minval = maxval = None
        for run in runs:
            if len(data[run]) <= skip_first:
                continue

            vals = data[run][metric].values[skip_first:]

            if minval is None or min(vals) < minval:
                minval = min(vals)
            if maxval is None or max(vals) > maxval:
                maxval = max(vals)

            plt.plot(
                data[run]['epoch'],
                data[run][metric],
                label=run if len(run) <= 33 else run[:20] + '...' + run[-10:],
                )

        plt.xlabel('Epoch')
        if up_to is not None:
            plt.xlim(skip_first, up_to)
        else:
            plt.xlim(skip_first)
        plt.ylabel(' '.join((metric.title().split('_'))))
        plt.ylim(minval * 0.99, maxval * 1.01)
        plt.grid()
        plt.legend()
        plt.show()


def _get_smoothed(series: pd.Series, smoothing: Union[float, int]):
    if isinstance(smoothing, int):
        return list(series.values[:(smoothing - 1)]) + list(np.convolve(
            series.values, np.ones(smoothing), 'valid'
            ) / smoothing)
    if isinstance(smoothing, float):
        vals = series.values
        new = [vals[0]]
        for i in range(1, len(vals)):
            new.append(new[i - 1] * smoothing + (1 - smoothing) * vals[i])
        return new

    raise Exception


def plot(
        root,
        metrics=None,
        exclude=None,
        skip_first: Optional[int] = 10,
        up_to: Optional[int] = None,
        smoothing: Optional[Union[float, int, None]] = 0.6,
        include: Optional[List[str]] = None,
        ):
    if metrics is None:
        metrics = ['eval_SeqAcc']

    if include is None:
        runs = [x for x in os.listdir(root) if os.path.isdir('/'.join((root, x)))]
    else:
        runs = include

    if exclude:
        runs = [x for x in runs if x not in exclude]

    runs = [x for x in runs if os.path.isfile('/'.join((root, x, 'summary.csv')))]

    data = {
        run: pd.read_csv('/'.join((root, run, 'summary.csv'))) for run in runs
        }

    for run in runs:
        bad_idxs = data[run]['epoch'] == 'epoch'
        data[run] = data[run][~bad_idxs]
        data[run] = data[run].astype(float)
        data[run]['run'] = run

    for run in runs:
        for metric in metrics:
            if 'top' in metric or 'Acc' in metric:
                if data[run][metric].max() > 1:
                    data[run][metric] /= 100

    if smoothing:
        metrics_smoothed = []
        for metric in metrics:
            metric_smoothed = ''.join((metric, '_smooth'))
            for run in runs:
                data[run][metric_smoothed] = _get_smoothed(data[run][metric], smoothing)
            metrics_smoothed.append(metric_smoothed)
        metrics.extend(metrics_smoothed)

    _plot(metrics, runs, data, skip_first, up_to)

    appended = pd.concat(data.values())
    table_metric = metrics[0]

    print(appended.groupby('run')[table_metric].max().sort_values())

    if smoothing:
        print(appended.groupby('run')[f'{table_metric}_smooth'].max().sort_values())

    print(appended.groupby('run')[table_metric].last().sort_values())


def main():
    args = parse_args()

    plot(
        root=args.dir,
        metrics=args.metrics,
        skip_first=args.skip_first,
        up_to=args.up_to,
        smoothing=args.smoothing,
        include=args.include,
        exclude=args.exclude,
        )


if __name__ == '__main__':
    main()
