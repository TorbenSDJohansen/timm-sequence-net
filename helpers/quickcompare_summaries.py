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
                label=run if len(run) <= 33 else run[:20] + '...' + run[-10:],
                )

        plt.xlabel('Epoch')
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
        smoothing: float or int or None = 0.6,
        include=None,
        ):
    if metrics is None:
        metrics = ['eval_top1']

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
            if 'top' in metric:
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

    _plot(metrics, runs, data, skip_first)

    appended = pd.concat(data.values())
    print(appended.groupby('run')['eval_top1'].max().sort_values())
    if smoothing:
        print(appended.groupby('run')['eval_top1_smooth'].max().sort_values())


def main():
    plot(
        root=r'Z:\faellesmappe\tsdj\timmsn\DC-manual',
        exclude=[
            # 'resnext50_32x4d-160-352-no-aug',
            # 'resmlp24',
            # 'resnext50_32x4d-160-352-random-erase-jitter',
            # 'resnext50_32x4d-160-352-dropout',
            # 'resnext50_32x4d-160-352-minimal-aug',
            # 'resnext50_32x4d-160-352-droppath',
            # 'resnext50_32x4d-160-352-dropout-droppath',
            # 'ig_resnext101_32x8d-160-352-rand-and-random-erase-jitter-dropout-droppath-pretrained',
            # 'resnext50_32x4d-high-lr',
            # 'resnext50_32x4d-higher-lr',
            # 'tf_efficientnetv2_s_in21k-old-aug-and-reg',
            # 'tf_efficientnetv2_s_in21k-old-reg',
            ],
        skip_first=20,
        metrics=['eval_top1'],
        smoothing=0.6,
        include=[
            # 'efficientnetv2_rw_s-230-1370',
            # 'efficientnetv2_rw_s-160-352-rand-and-random-erase-jitter-dropout-droppath-pretrained',
            # 'efficientnetv2_rw_s-new-defaults',
            # 'efficientnetv2_rw_s-new-defaults-Resize',
            # 'efficientnetv2_rw_s-new-defaults-ResizePad',
            # 'tf_efficientnetv2_s_in21ft1k',
            # 'tf_efficientnetv2_s_in21k',
            # 'tf_efficientnetv2_s_in21k-no-clip',
            # 'tf_efficientnetv2_s_in21k-no-clip-old-aug-and-reg-with-ResizePad',
            # 'tf_efficientnetv2_s_in21k-no-ResizePad',
            # 'tf_efficientnetv2_s_in21k-old-aug',
            # 'tf_efficientnetv2_s_in21k-old-aug-and-reg',
            # 'tf_efficientnetv2_s_in21k-old-reg',
            # 'tf_efficientnetv2_s_in21k-old-aug-ResizePad',
            # 'tf_efficientnetv2_s_in21k-paper-like',
            # 'efficientnetv2_rw_s-new-defaults-ResizePad-lbc',
            'tf_efficientnetv2_s_in21k-old-aug-Resize',
            'tf_efficientnetv2_s_in21k-RW-settings',
            ]
        )


if __name__ == '__main__':
    main()
