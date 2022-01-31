# -*- coding: utf-8 -*-
"""
Created on Tue Aug 24 17:37:41 2021

@author: sa-tsdj


SequenceNet-like parser to prepare data.
"""


import os
import types

import numpy as np

from sklearn.model_selection import train_test_split

from timm.data.parsers.parser import Parser


def split_sample(labels: np.ndarray, val_size: int or float, seed: int = 1) -> tuple:
    ''' Split based on integer or float. '''
    if isinstance(val_size, float) and val_size == 0.0:
        return labels, None
    if isinstance(val_size, float) and val_size == 1.0:
        return None, labels

    return train_test_split(labels, test_size=val_size, random_state=seed)


class ParserSequenceNet(Parser):
    def __init__(
            self,
            labels_raw: np.ndarray,
            transform_to_label: types.FunctionType,
        ):
        super().__init__()

        self.transform_to_label = transform_to_label
        # TODO consider if use of array vs. list
        self.samples = self._instantiate_labels(labels_raw)

    def __getitem__(self, index):
        path, target = self.samples[index]
        return open(path, 'rb'), target

    def __len__(self):
        return len(self.samples)

    def _filename(self, index, basename=False, absolute=False):
        filename = self.samples[index][0]
        if basename:
            filename = os.path.basename(filename)
        elif not absolute:
            filename = os.path.relpath(filename, self.root)
        return filename

    def _instantiate_labels(self, labels_raw: np.ndarray) -> np.ndarray:
        ''' This method instantiates the labels by loading and transforming
        them from raw sequences to lists of floats.
        '''
        labels_raw[:, 1] = list(map(self.transform_to_label, labels_raw[:, 1]))
        # It is assumed that bad labels are returned as None from
        # `self.transform_to_label`, and hence None are now removed.
        self.nb_dropped = len([x for x in labels_raw[:, 1] if x is None])
        print(f'Dropped {self.nb_dropped} observations due to bad labels.')
        good_idxs = [i for i, x in enumerate(labels_raw[:, 1]) if x is not None]
        labels = labels_raw[good_idxs]

        return labels

    def lower(self): # Hack to avoid lower casting issue in timm.data.dataset_factory pylint: disable=C0116
        return self

    def startswith(self, argument): # Hack to avoid start swith issue in timm.data.dataset_factory pylint: disable=W0613, R0201, C0116
        return False


class ParserSequenceNetv2(Parser):
    def __init__(self, samples: np.ndarray, nb_dropped: int = None):
        super().__init__()
        self.samples = samples
        self.nb_dropped = nb_dropped

    def __getitem__(self, index):
        path, target = self.samples[index]
        return open(path, 'rb'), target

    def __len__(self):
        return len(self.samples)

    def _filename(self, index, basename=False, absolute=False):
        filename = self.samples[index][0]
        if basename:
            filename = os.path.basename(filename)
        elif not absolute:
            filename = os.path.relpath(filename, self.root)
        return filename

    def lower(self): # Hack to avoid lower casting issue in timm.data.dataset_factory pylint: disable=C0116
        return self

    def startswith(self, argument): # Hack to avoid start swith issue in timm.data.dataset_factory pylint: disable=W0613, R0201, C0116
        return False

    @staticmethod
    def _instantiate_labels(
            labels_raw: np.ndarray,
            transform_to_label: types.FunctionType,
        ) -> np.ndarray:
        ''' This method instantiates the labels by loading and transforming
        them from raw sequences to lists of floats.
        '''
        labels_raw[:, 1] = list(map(transform_to_label, labels_raw[:, 1]))
        # It is assumed that bad labels are returned as None from
        # `transform_to_label`, and hence None are now removed.
        nb_dropped = len([x for x in labels_raw[:, 1] if x is None])
        good_idxs = [i for i, x in enumerate(labels_raw[:, 1]) if x is not None]
        labels = labels_raw[good_idxs]

        return labels, nb_dropped

    @classmethod
    def constructor(
            cls,
            args,
            labels_raw: np.ndarray,
            transform_to_label: types.FunctionType,
            split: int or float = 0.,
        ):
        if isinstance(split, float) and split == 1.:
            raise ValueError('Using entire sample for second split is not allowed.')

        labels, nb_dropped = cls._instantiate_labels(labels_raw, transform_to_label)
        if args.local_rank == 0:
            print(f'Dropped {nb_dropped} observations due to bad labels.')

        if split == 0:
            return cls(labels, nb_dropped)

        labels_1, labels_2 = split_sample(labels, split)

        return cls(labels_1), cls(labels_2)


class ParserSequenceNetPredict(Parser):
    def __init__(self, files: np.ndarray):
        super().__init__()
        self.files = files

    def __getitem__(self, index):
        path = self.files[index]
        return open(path, 'rb'), None # None is the "label" - which is unknown.

    def __len__(self):
        return len(self.files)

    def _filename(self, index, basename=False, absolute=False):
        filename = self.files[index]
        if basename:
            filename = os.path.basename(filename)
        elif not absolute:
            filename = os.path.relpath(filename, self.root)
        return filename

    def lower(self): # Hack to avoid lower casting issue in timm.data.dataset_factory pylint: disable=C0116
        return self

    def startswith(self, argument): # Hack to avoid start swith issue in timm.data.dataset_factory pylint: disable=W0613, R0201, C0116
        return False
