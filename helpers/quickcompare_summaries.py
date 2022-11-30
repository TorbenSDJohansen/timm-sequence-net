# -*- coding: utf-8 -*-
"""
Created on Fri Sep 17 14:14:59 2021

@author: sa-tsdj
"""


import os

import numpy as np
import pandas as pd

from matplotlib import pyplot as plt


def _plot(metrics, runs, data, skip_first, up_to):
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


def _get_smoothed(series, smoothing):
    if isinstance(smoothing, int):
        return list(series.values[:(smoothing - 1)]) + list(np.convolve(
            series.values, np.ones(smoothing), 'valid'
            ) / smoothing)
    elif isinstance(smoothing, float):
        vals = series.values
        new = [vals[0]]
        for i in range(1, len(vals)):
            new.append(new[i - 1] * smoothing + (1 - smoothing) * vals[i])
        return new
    else:
        raise Exception


def plot(
        root,
        metrics=None,
        exclude=None,
        skip_first: int or None = 10,
        up_to: int = None,
        smoothing: float or int or None = 0.6,
        include=None,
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
    acc_metric = 'eval_top1' if 'top1' in metrics else 'eval_SeqAcc' # FIXME breaks when metrics is not None but also not contains eval_SeqAcc

    print(appended.groupby('run')[acc_metric].max().sort_values())
    
    if smoothing:
        print(appended.groupby('run')[f'{acc_metric}_smooth'].max().sort_values())

    print(appended.groupby('run')[acc_metric].last().sort_values())
