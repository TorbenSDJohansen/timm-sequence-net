"""
@author: tsdj

"""


import os
import warnings

import numpy as np

from numpy.typing import NDArray

from timmsn.data.parsers import (
    gather_sqnet_arrays,
)
from argparser import parse_args


warnings.filterwarnings('always', category=DeprecationWarning, module='timmsn')


def save(fname: str, arr: NDArray):
    if os.path.isfile(fname):
        raise FileExistsError(f'File {fname} already exists. Terminating.')

    np.save(fname, arr)


def main():
    args, _ = parse_args()

    if len(args.dataset) == 1:
        args.dataset = args.dataset[0]

    if args.formatter is None:
        raise ValueError('Must provide value for option --formatter.')

    labels_raw_train, labels_raw_eval = gather_sqnet_arrays(
        purpose='train',
        dataset=args.dataset,
        data_dir=args.data_dir,
        dataset_structure=args.dataset_structure,
        evalset=args.evalset,
        split=args.data_split,
        dataset_cells=args.dataset_cells,
        dataset_cells_eval=args.dataset_cells_eval,
        labels_subdir=args.labels_subdir,
    )

    # TODO test run w/o eval written
    # TODO test with subset of cells

    fn_out_train = os.path.join(args.output, 'train_labels.npy')
    fn_out_eval = os.path.join(args.output, 'eval_labels.npy')

    save(fn_out_train, labels_raw_train)

    if labels_raw_eval is not None:
        save(fn_out_eval, labels_raw_eval)


if __name__ == '__main__':
    main()
