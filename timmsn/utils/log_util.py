# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


import os
import csv
import argparse
import pathlib
import hashlib

from typing import Union, Iterable, Callable
from collections import OrderedDict

import torchvision

import numpy as np

from .results_util import MontageMaker

has_cv2 = False # pylint: disable=C0103
try:
    import cv2
    has_cv2 = True # pylint: disable=C0103
except ImportError:
    pass

try:
    import wandb
except ImportError:
    pass


def initial_log(
        args: argparse.Namespace,
        output_dir: Union[str, pathlib.Path],
        loader_train: Iterable,
        loader_eval: Iterable,
        clean_pred: Callable,
        log_wandb: bool = False,
        mixup_fn: Callable = None,
        ):
    ''' Perform small initial log of batch of train images, batch of eval
    images, and montage of train images with labels.
    '''
    images_train_batch, _target = next(iter(loader_train))

    if not args.prefetcher and mixup_fn is not None:
        images_train_batch, _ = mixup_fn(images_train_batch, _target)

    torchvision.utils.save_image(
        images_train_batch,
        os.path.join(output_dir, 'train-batch.jpg'),
        padding=0,
        normalize=True)

    images_eval_batch, _ = next(iter(loader_eval))
    torchvision.utils.save_image(
        images_eval_batch,
        os.path.join(output_dir, 'eval-batch.jpg'),
        padding=0,
        normalize=True)

    idxs = np.random.choice(range(len(loader_train.dataset.parser.samples)), 20, replace=False)
    samples = loader_train.dataset.parser.samples[idxs]
    files = samples[:, 0]
    labels = np.array([x for x in samples[:, 1]])
    labels_clean = np.array(list(map(clean_pred, labels.astype(int))))

    if has_cv2 and not args.read_from_tar:
        montage_maker = MontageMaker(
            files=files,
            im_shape=tuple(args.input_size[-2:][::-1]),
            targets=labels_clean.astype(str),
            )
        montage = montage_maker.build_simple_montage((2, 10))
        cv2.imwrite(os.path.join(output_dir, 'montage.jpg'), montage) # pylint: disable=E1101
    else:
        montage = None

    if log_wandb:
        info = {
            'train-batch': wandb.Image(images_train_batch),
            'eval-batch': wandb.Image(images_eval_batch)
            }

        if montage is not None:
            info['montage'] = montage

        wandb.log(info)


def update_summary(epoch, metrics, filename, write_header=False, log_wandb=False):
    rowd = OrderedDict(epoch=epoch)
    rowd.update(metrics)

    with open(filename, mode='a') as summary:
        writer = csv.DictWriter(summary, fieldnames=rowd.keys())

        if write_header:
            writer.writeheader()

        writer.writerow(rowd)

    if log_wandb:
        wandb.log(rowd)


def pathhash(output_dir: str, target_len: int = 20):
    output_dir = os.path.normpath(output_dir).split(os.path.sep)
    output_dir = ''.join(output_dir)

    abbrev = hashlib.sha256(output_dir.encode()).hexdigest()

    if len(abbrev) < target_len:
        abbrev += '0' * (target_len - len(abbrev))
    elif len(abbrev) > target_len:
        abbrev = abbrev[:target_len]

    return abbrev


def wandb_init(
        output_dir: str,
        project: str,
        name: str,
        resume: str,
        config: argparse.Namespace,
        ):
    _dir = os.path.join('./wandb', pathhash(output_dir))

    if not os.path.exists(_dir):
        os.makedirs(_dir)

    wandb.init(
        project=project,
        name=name,
        dir=_dir,
        resume=resume,
        config=config,
        )
