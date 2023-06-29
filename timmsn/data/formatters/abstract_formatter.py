# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


import abc

from typing import List, Union

import numpy as np


class AbstractFormatter(abc.ABC):
    ''' Formatter base class.
    '''
    @abc.abstractmethod
    def transform_label(self, raw_input: str) -> Union[np.ndarray[float], None]:
        """
        Transform input string to 1d array of integers (represented as floats).

        Parameters
        ----------
        raw_input : str
            Input string, such as "torben" or "1234", to be formatted for use
            by neural network.

        Returns
        -------
        Union[np.ndarray[float], None]
            1d array of integers; these are represented by floats for use in
            neural network. If not able to transform label, return None.

        """
        ...

    @abc.abstractmethod
    def clean_pred(self, raw_pred: np.ndarray[int], assert_consistency: bool = True) -> str:
        """
        1d array of integers representing a prediction from a neural network.

        Parameters
        ----------
        raw_pred : np.ndarray[int]
            1d array of integers..
        assert_consistency : bool, optional
            Whether to check for "cycle consistency", i.e., whether the cleaned
            prediction can be mapped back to its raw form. The default is True.

        Returns
        -------
        Union[str, None]
            Cleaned prediction (in the form of a string).

        """
        ...

    @abc.abstractmethod
    @property
    def max_seq_len(self) -> int:
        """
        Return the maximum sequence length of the formatter. Note that this
        includes BOS_IDX, EOS_IDX when applicable, i.e., a classification task,
        meaning a sequence length of 1, may return a length of 3 if the given
        formatter pre-/append those.


        Returns
        -------
        int
            Maximum sequence length.

        """
        ...

    @abc.abstractmethod
    @property
    def num_classes(self) -> List[int]:
        """
        Number of classes of each element in sequence.

        Returns
        -------
        List[int]
            Number of classes of each element in sequence..

        """
        ...
