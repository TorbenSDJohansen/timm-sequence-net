"""
@author: tsdj

"""


import os
import sqlite3
import warnings

from numpy.typing import NDArray

import pandas as pd

from timmsn.data.parsers import (
    gather_sqnet_arrays,
)
from argparser import parse_args


warnings.filterwarnings('always', category=DeprecationWarning, module='timmsn')


def save(fname: str, arr: NDArray, table: str = 'images', batch: int = 100_000):
    if os.path.isfile(fname):
        raise FileExistsError(f'File {fname} already exists. Terminating.')

    df = pd.DataFrame(arr)

    df_path = df.iloc[:, 0].astype(str)
    df_label = df.iloc[:, 1].astype(str)

    con = sqlite3.connect(fname)
    cur = con.cursor()
    cur.execute('PRAGMA journal_mode=WAL;')
    cur.execute('PRAGMA synchronous=NORMAL;')
    cur.execute(f'CREATE TABLE {table} (id INTEGER PRIMARY KEY, path TEXT NOT NULL, label TEXT NOT NULL);')

    n = len(df)
    start_id = 1
    for start in range(0, n, batch):
        end = min(start + batch, n)
        # Create a lazy generator of (id, path, label) to avoid large intermediate lists
        rows_slice0 = df_path.iloc[start:end]
        rows_slice1 = df_label.iloc[start:end]
        gen = ((i, p, l) for i, (p, l) in enumerate(zip(rows_slice0, rows_slice1), start=start_id))
        cur.executemany(f'INSERT INTO {table}(id, path, label) VALUES (?,?,?)', gen)
        start_id += (end - start)

    con.commit()
    con.close()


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

    fn_out_train = os.path.join(args.output, 'train_labels.db')
    fn_out_eval = os.path.join(args.output, 'eval_labels.db')

    save(fn_out_train, labels_raw_train)

    if labels_raw_eval is not None:
        save(fn_out_eval, labels_raw_eval)


if __name__ == '__main__':
    main()
