# -*- coding: utf-8 -*-
"""
@author: sa-tsdj

"""


import argparse
import os
import tarfile

from typing import List, Union


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument('--image-dir', type=str)
    parser.add_argument('--folders', type=str, nargs='+', default=None)

    args = parser.parse_args()

    return args


def create_tar(
        image_dir: Union[str, os.PathLike],
        folders_subset: Union[List[Union[str, os.PathLike]], None],
        ):
    tarname = os.path.join(os.path.dirname(image_dir), 'minipics.tar')

    if os.path.isfile(tarname):
        raise FileExistsError(f'tar file {tarname} already exists')

    folders = [os.path.join(image_dir, x) for x in os.listdir(image_dir)]
    folders = [x for x in folders if os.path.isdir(x)]

    if folders_subset is not None:
        folders = [f for f in folders if os.path.basename(f) in folders_subset]

    with tarfile.open(tarname, 'w') as tar:
        for folder in folders:
            print(f'Adding images from {os.path.basename(folder)}')
            folder = os.path.join(image_dir, folder)
            tar.add(folder, arcname=os.path.basename(folder))


def main():
    args = parse_args()
    create_tar(image_dir=args.image_dir, folders_subset=args.folders)


if __name__ == '__main__':
    main()
