# -*- coding: utf-8 -*-
"""
@author: tsdj

Script to contain a few simple functions to avoid code copying between scripts.
"""


import os

from typing import Dict, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd


ALLOWED_FILETYPES = {'.npy', '.csv'}

def load_label_file(file: str) -> np.ndarray:
    if file[-4:] == '.npy':
        return np.load(file, allow_pickle=True)
    if file[-4:] == '.csv':
        return pd.read_csv(file, keep_default_na=False).values

    raise ValueError(f'file must be .npy or .csvo, gto {file}')


def _remove_labels_with_no_image(image_dir: str, labels: np.ndarray) -> np.ndarray:
    ''' This method ensures that only files where we have the label and
    the image are maintained.
    '''
    image_files = os.listdir(image_dir)

    labels_dict = {labels[i, 0]: labels[i, 1] for i in range(len(labels))}
    overlap = set(image_files).intersection(set(labels[:, 0])) # FIXME detect if duplicated in labels before this is done!! Method to keep track of how many dropped due to intersect reqr.
    labels_dict_pruned = {
        k: v for k, v in labels_dict.items() if k in overlap
        }

    labels_array = np.array(
        [[x, y] for x, y in labels_dict_pruned.items()],
        dtype=object,
        )

    return labels_array


def _get_labels_info(cells: list, root_labels: str, root_images: str) -> dict:
    labels_info = {}

    for cell in cells:
        label_dir = os.path.dirname(os.path.join(root_labels, cell[0]))
        fname_prefix = os.path.basename(cell[0])

        pot_files = [x for x in os.listdir(label_dir) if x.startswith(fname_prefix)]
        pot_files = [x for x in pot_files if x[len(fname_prefix):] in ALLOWED_FILETYPES]

        if len(pot_files) != 1:
            raise ValueError(f'Multiple potential label files {pot_files}')

        labels_info[cell] = {
            'labels': os.path.join(label_dir, pot_files[0]),
            'image_dir': os.path.join(root_images, cell[1] + '/'),
            }

    return labels_info


def prepare_labels(cells: list, root_labels: str, root_images: str) -> np.ndarray:
    """
    Convinience for label load. Takes a list of cells (the naming is used to
    refer to the fact that we often use minipics of cells from tables - they
    need not be cells. Just any list of strings such that the strings are
    names of the label files in `root_labels` and subfolders in `root_images`).
    The function works by considering each element of `cells` and "mapping" to
    the labels and images by using, respectively, `root_labels` and
    `root_images`.
    Then, one element at a time, it loads the labels and ensures that only
    labels where the associated image exists are kept. This solves problems
    where our labels contain images we have not been able to crop, for example.
    It also adds the path to the filename (such that a simple filename is
    transformed to a full path + filename).
    Finally, all label files are concatenated to create one array of labels.

    Parameters
    ----------
    cells : list
        List of strings, each of which refers to a label file (an appropriate
        filetype, the first column of which is the filename and the second
        column is the label) and a folder with images. The elements may
        alternatively be tuples of exactly 2 elements, the first of which refers
        to the label file and the second of which refers to the image
        directory. This is useful if the name of the label file and its
        corrosponding image directory does not match. You may mix strings and
        2-tuples.
    root_labels : str
        The directory containing all the label files.
    root_images : str
        The directory containing all the image folders. Images can be any
        standard type (.png, .jpg, etc.).

    Returns
    -------
    labels_merged : np.ndarray
        Array of labels. Consist of two columns, this first of which is the
        filename (WITH full path) and the second of which is the labels.

    """
    cells = cells.copy()

    for i, element in enumerate(cells):
        if isinstance(element, str):
            cells[i] = (element, element)
        else:
            assert isinstance(element, tuple) and len(element) == 2

    labels_info = _get_labels_info(cells, root_labels, root_images)

    for i, value in enumerate(labels_info.values(), start=1):
        print(f'Scanning folder {i} of {len(labels_info)} ({value["image_dir"]})')

        value['array'] = _remove_labels_with_no_image(
            image_dir=value['image_dir'],
            labels=load_label_file(value['labels']),
            )
        value['array'][:, 0] = [
            ''.join((value['image_dir'], f)) for f in value['array'][:, 0]
            ] # add path

    labels_merged = np.concatenate(
        [value['array'] for value in labels_info.values()]
        )

    return labels_merged


def remove_labels_with_no_image_from_tar(
        tar_fnames_set: Set[str],
        labels: np.ndarray,
        image_prefix: str,
        ) -> np.ndarray:
    ''' This method ensures that only files where we have the label and
    the image are maintained.

    '''
    # Add image prefix to find image in tar; do NOT use os.path.join, as that
    # may merge by "\\", which then cannot be used to find image in tar
    labels[:, 0] = ['/'.join([image_prefix, f]) for f in labels[:, 0]]

    if len(labels[:, 0]) != len(set(labels[:, 0])):
        raise ValueError('duplicate in labels')

    labels_dict = {labels[i, 0]: labels[i, 1] for i in range(len(labels))}
    overlap = tar_fnames_set.intersection(set(labels[:, 0]))

    labels_dict_pruned = {
        k: v for k, v in labels_dict.items() if k in overlap
        }

    labels_array = np.array(
        [[x, y] for x, y in labels_dict_pruned.items()],
        dtype=object,
        )

    return labels_array


def get_tarball_labels_info(
        cells: List[Tuple[Union[str, os.PathLike], str]],
        ) -> List[Dict[str, Union[str, os.PathLike]]]:
    labels_info = []

    for cell in cells:
        label_dir, fname_prefix = os.path.split(cell[0])

        pot_files = [x for x in os.listdir(label_dir) if x.startswith(fname_prefix)]
        pot_files = [x for x in pot_files if x[len(fname_prefix):] in ALLOWED_FILETYPES]

        if len(pot_files) != 1:
            raise ValueError(f'Multiple potential label files {pot_files}')

        labels_info.append({
            'labels': os.path.join(label_dir, pot_files[0]),
            'image_prefix': cell[1],
            })

    return labels_info


def prepare_labels_tarball(
        cells: List[Tuple[Union[str, os.PathLike], str]],
        tar_fnames_set: Set[str],
        ) -> np.ndarray:
    cells = cells.copy()

    for i, element in enumerate(cells):
        if isinstance(element, str):
            cells[i] = (element, element)
        else:
            if not isinstance(element, tuple) and len(element) == 2:
                raise ValueError(f'Each element of cells must be str or 2-element tuple, got {element}')

    labels_info = get_tarball_labels_info(cells)

    for value in labels_info:
        value['array'] = remove_labels_with_no_image_from_tar(
            tar_fnames_set=tar_fnames_set,
            labels=load_label_file(value['labels']),
            image_prefix=value['image_prefix'],
            )

    labels_merged = np.concatenate(
        [value['array'] for value in labels_info]
        )

    return labels_merged


def prepare_fnames(
        cells: List[str],
        root_images: str,
        filetypes: Optional[Union[str, List[str]]] = None,
        ) -> np.ndarray:
    """
    Prepares an array of image file names to be used for, for example,
    prediction from models.

    Parameters
    ----------
    cells : list
        List of strings, each of which refers to a a folder with images. In
        case the list consists of 2-tuples (possible in `prepare_labels`), the
        second element of the tuples are correctly used to identify the image
        directory.
    root_images : str
        The directory containing all the image folders. Images can be any
        standard type (.png, .jpg, etc.).
    filetypes : str or List[str], optional
        An optional option to filter files from a folder. Only file types
        matching those specified by `filetypes` are kept. The default is None.

    Returns
    -------
    image_files_array : np.ndarray
        Array of shape (n,) with filesnames. Importantly, these include the
        full path to the file.

    """
    cells = cells.copy()

    assert isinstance(cells, (list, tuple))
    assert len(set(cells)) == len(cells)

    for i, element in enumerate(cells):
        if isinstance(element, tuple):
            assert len(element) == 2
            cells[i] = element[1]
        else:
            assert isinstance(element, str)

    image_dirs = {c: os.path.join(root_images, c + '/') for c in cells}
    image_files = {c: os.listdir(imdir) for c, imdir in image_dirs.items()}

    if filetypes is not None:
        if isinstance(filetypes, str):
            filetypes = [filetypes]
        else:
            assert isinstance(filetypes, (list, tuple))

        for key, value in image_files.items():
            image_files[key] = [x for x in value if x.split('.')[-1] in filetypes]

    for key, value in image_files.items():
        image_files[key] = [''.join((image_dirs[key], x)) for x in value]

    image_files_array = np.concatenate(list(image_files.values()))

    # Below check should be redundant... maybe remove it
    assert len(set(image_files_array)) == len(image_files_array)

     # The recast is for memory, important for pickling in multithreading
    return np.array(image_files_array, dtype=object)


def prepare_fnames_tarball(
        cells: list[tuple[str | os.PathLike, str]],
        tar_names: List[Union[str, os.PathLike]],
        filetypes: str | list[str] | None = None,
        ) -> np.ndarray:
    cells = cells.copy()

    assert isinstance(cells, (list, tuple))
    assert len(set(cells)) == len(cells)

    for i, element in enumerate(cells):
        if isinstance(element, tuple):
            assert len(element) == 2
            cells[i] = element[1]
        else:
            assert isinstance(element, str)

    cells = set(cells)
    filetypes = None if filetypes is None else set(filetypes)
    image_files = []

    for file in tar_names:
        cell_name, fname = os.path.split(file)

        if cell_name not in cells:
            continue

        if filetypes is not None:
            if fname.split('.')[-1] not in filetypes:
                continue

        image_files.append(file)

    image_files_array = np.array(image_files)

     # The recast is for memory, important for pickling in multithreading
    return np.array(image_files_array, dtype=object)
