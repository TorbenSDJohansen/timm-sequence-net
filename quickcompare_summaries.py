# -*- coding: utf-8 -*-
"""
Created on Fri Sep 17 14:14:59 2021

@author: sa-tsdj
"""


import os

import numpy as np
import pandas as pd

from matplotlib import pyplot as plt


def _plot(metrics, runs, data, skip_first):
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
                label=run if len(run) <= 25 else run[:10] + '...' + run[-10:],
                )

        plt.xlabel('Epoch')
        plt.xlim(skip_first)
        plt.ylabel(' '.join((metric.title().split('_'))))
        plt.ylim(minval * 0.99, maxval * 1.01)
        plt.grid()
        plt.legend()
        plt.show()


def _get_smoothed(series, smooth_window):
    if isinstance(smooth_window, int):
        return list(series.values[:(smooth_window - 1)]) + list(np.convolve(
            series.values, np.ones(smooth_window), 'valid'
            ) / smooth_window)
    elif isinstance(smooth_window, float):
        vals = series.values
        new = [vals[0]]
        for i in range(1, len(vals)):
            new.append(new[i - 1] * smooth_window + (1 - smooth_window) * vals[i])
        return new
    else:
        raise Exception


def plot(
        root,
        metrics=None,
        exclude=None,
        skip_first=0,
        smooth_window: int = None,
        include=None,
        ):
    if metrics is None:
        metrics = ['eval_top1', 'eval_loss']

    if include is None:
        runs = [x for x in os.listdir(root) if os.path.isdir('/'.join((root, x)))]
    else:
        runs = include

    if exclude:
        runs = [x for x in runs if x not in exclude]

    data = {
        run: pd.read_csv('/'.join((root, run, 'summary.csv'))) for run in runs
        }

    for run in runs:
        bad_idxs = data[run]['epoch'] == 'epoch'
        data[run] = data[run][~bad_idxs]
        data[run] = data[run].astype(float)
        data[run]['run'] = run

    if smooth_window:
        metrics_smoothed = []
        for metric in metrics:
            metric_smoothed = ''.join((metric, '_smooth'))
            for run in runs:
                data[run][metric_smoothed] = _get_smoothed(data[run][metric], smooth_window)
            metrics_smoothed.append(metric_smoothed)
        metrics.extend(metrics_smoothed)

    _plot(metrics, runs, data, skip_first)

    appended = pd.concat(data.values())
    print(appended.groupby('run')['eval_top1'].max().sort_values())
    if smooth_window:
        print(appended.groupby('run')['eval_top1_smooth'].max().sort_values())


def main():
    plot(
        root=r'Z:\faellesmappe\tsdj\timmsn\DC-manual',
        exclude=[
            'resnext50_32x4d-160-352-no-aug',
            'resmlp24',
            'resnext50_32x4d-160-352-random-erase-jitter',
            'resnext50_32x4d-160-352-dropout',
            'resnext50_32x4d-160-352-minimal-aug',
            'resnext50_32x4d-160-352-droppath',
            'resnext50_32x4d-160-352-dropout-droppath',
            'ig_resnext101_32x8d-160-352-rand-and-random-erase-jitter-dropout-droppath-pretrained',
            'resnext50_32x4d-high-lr',
            'resnext50_32x4d-higher-lr',
            ],
        skip_first=10,
        smooth_window=0.6,
        include=[
            # 'resnext50_32x4d-160-352-rand-and-random-erase-jitter-dropout-droppath-pretrained',
            # 'resnext50_32x4d-160-352-rand-and-random-erase-jitter-dropout-droppath',
            # 'resnet50',
            # 'resnext50_32x4d-high-lr',
            # 'resnext50_32x4d-low-lr',
            # 'resnext50_32x4d-higher-lr',
            # 'resnext50_32x4d-lower-lr',
            'regnety_032-160-352-rand-and-random-erase-jitter-dropout-droppath-pretrained',
            'efficientnetv2_rw_s-160-352-rand-and-random-erase-jitter-dropout-droppath-pretrained',
            'efficientnetv2_rw_m-160-352-rand-and-random-erase-jitter-dropout-droppath-pretrained',
            ],
        )


if __name__ == '__main__':
    main()
