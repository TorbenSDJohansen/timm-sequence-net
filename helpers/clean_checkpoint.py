# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


import os
import argparse


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--folders', type=str, nargs='+')
    parser.add_argument('--keep', type=str, choices=['last', 'last-and-best', 'none'], default='last')
    parser.add_argument('--on-subfolders', action='store_true', default=False)

    args = parser.parse_args()

    return args


def remove(folder: str, keep: str) -> int:
    files = os.listdir(folder)
    files = [x for x in files if os.path.isfile(os.path.join(folder, x))]

    to_delete = [x for x in files if x.endswith('.pth.tar')]

    if keep.startswith('last') and 'last.pth.tar' in to_delete:
        to_delete.pop(to_delete.index('last.pth.tar'))

    if keep == 'last-and-best' and 'model_best.pth.tar' in to_delete:
        to_delete.pop(to_delete.index('model_best.pth.tar'))

    for file in to_delete:
        os.remove(os.path.join(folder, file))

    return len(to_delete)


def main():
    args = parse_args()

    folders = args.folders
    keep = args.keep
    on_subfolders = args.on_subfolders

    if on_subfolders:
        if len(folders) > 1:
            raise ValueError('Not possible to specify multiples --folders if --on-subfolders specified.')

        root = folders[0]
        folders = [os.path.join(root, x) for x in os.listdir(root)]
        folders = [x for x in folders if os.path.isdir(x)]

    files_deleted = 0

    for folder in folders:
        files_deleted += remove(folder, keep)

    print(f'Deleted {files_deleted} files.')


if __name__ == '__main__':
    main()
