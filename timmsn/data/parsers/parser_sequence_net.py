# -*- coding: utf-8 -*-
"""
Created on Tue Aug 24 17:37:41 2021

@author: sa-tsdj


SequenceNe-like parser to prepare data.
"""


import os
import types

import numpy as np

from timm.data.parsers.parser import Parser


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

    def lower(self): # Hack to avoid lower casting issue in timm.data.dataset_factory
        return self

    def startswith(self, argument): # Hack to avoid start swith issue in timm.data.dataset_factory
        return False


