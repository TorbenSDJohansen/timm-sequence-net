"""
@author: tsdj

SequenceNet-like parser to prepare data.

"""


import io
import os
import shutil
import sqlite3
import tarfile
import types

from typing import (
    Any,
    Dict,
    List,
    Optional,
    Tuple,
    TypeAlias,
    Union,
)

import numpy as np

from numpy.typing import NDArray
from torch.utils.data import get_worker_info

try:
    from timm.data.parsers.parser import Parser
except ModuleNotFoundError: # for newer versions of timm
    from timm.data.readers.reader import Reader as Parser

from timmsn.data.formatters import create_formatter, list_formatters
from timmsn.utils import (
    prepare_labels,
    prepare_labels_tarball,
    prepare_fnames,
    prepare_fnames_tarball,
)

try:
    from sklearn.model_selection import train_test_split
except ImportError:
    pass


SplitSample: TypeAlias = Union[
    Tuple[NDArray, NDArray],
    Tuple[NDArray, None],
    Tuple[None, NDArray],
    List[NDArray], # this is needed to appease `train_test_split`
]

def split_sample(
        labels: NDArray,
        val_size: Union[int, float],
        seed: int = 1,
        ) -> SplitSample:
    ''' Split based on integer or float.
    '''

    if isinstance(val_size, float) and val_size == 0.0:
        return labels, None

    if isinstance(val_size, float) and val_size == 1.0:
        return None, labels

    return train_test_split(labels, test_size=val_size, random_state=seed)


class ParserSequenceNet(Parser):
    def __init__(self, samples: NDArray, nb_dropped: Optional[int] = None):
        super().__init__()
        self.root = ''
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
            filename = os.path.relpath(filename, self.root) # TODO would we want to always avoid this?
        return filename

    def lower(self): # Hack to avoid lower casting issue in timm.data.dataset_factory pylint: disable=C0116
        return self

    def startswith(self, argument): # Hack to avoid start swith issue in timm.data.dataset_factory pylint: disable=W0613, C0116
        return False

    @staticmethod
    def _instantiate_labels(
            labels_raw: NDArray,
            transform_to_label: types.FunctionType,
        ) -> Tuple[NDArray, int]:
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
            labels_raw: np.ndarray,
            transform_to_label: types.FunctionType,
            verbose: int = 0,
            split: Union[int, float] = 0.,
        ):
        if isinstance(split, float) and split == 1.:
            raise ValueError('Using entire sample for second split is not allowed.')

        labels, nb_dropped = cls._instantiate_labels(labels_raw, transform_to_label)

        if verbose == 0:
            print(f'Dropped {nb_dropped} observations due to bad labels.')

        if split == 0:
            return cls(labels, nb_dropped)

        labels_1, labels_2 = split_sample(labels, split)

        return cls(labels_1), cls(labels_2)


class ParserSequenceNetFromDB(Parser):
    def __init__(
            self,
            fn_labels: str,
            transform_to_label: types.FunctionType,
        ):
        super().__init__()
        self.root = ''
        self.fn_labels = fn_labels
        self.num_samples = self.get_num_samples()
        self.transform_to_label = transform_to_label

        self.con = None
        self.cur = None

    def get_num_samples(self, table: str = 'images') -> int:
        con = sqlite3.connect(f'file:{self.fn_labels}?mode=ro', uri=True)
        cur = con.cursor()
        cur.execute(f'SELECT MAX(id) FROM {table}')
        num_samples = cur.fetchone()[0] or 0
        con.close()

        return num_samples

    def get_row(self, index) -> tuple[str, str]:
        if index < 0 or index >= self.num_samples:
            raise IndexError("index out of range")

        if self.con is None or self.cur is None:
            self.con = sqlite3.connect(f"file:{self.fn_labels}?mode=ro", uri=True)
            self.cur = self.con.cursor()

        self.cur.execute("SELECT path, label FROM images WHERE id = ?", (index + 1,))
        row = self.cur.fetchone()

        if row is None:
            raise IndexError("index out of range")

        return row[0], row[1]

    def __getitem__(self, index):
        path, target = self.get_row(index)
        return open(path, 'rb'), self.transform_to_label(target)

    def __len__(self):
        return self.num_samples

    def _filename(self, index, basename=False, absolute=False):
        filename, _ = self.get_row(index)

        if basename:
            filename = os.path.basename(filename)
        elif not absolute:
            filename = os.path.relpath(filename, self.root) # TODO would we want to always avoid this?

        return filename

    def lower(self): # Hack to avoid lower casting issue in timm.data.dataset_factory pylint: disable=C0116
        return self

    def startswith(self, argument): # Hack to avoid start swith issue in timm.data.dataset_factory pylint: disable=W0613, C0116
        return False

    def __getstate__(self):
        state = dict(self.__dict__)
        state['con'] = None
        state['cur'] = None
        return state


class ParserTar(ParserSequenceNet):
    ''' Inspired by https://github.com/jotaf98/simple-tar-dataset
    '''
    def __init__(
            self,
            samples: np.ndarray,
            tar: Union[str, os.PathLike, 'ParserTar'],
            nb_dropped: Optional[int] = None,
            ):
        super().__init__(samples, nb_dropped)

        if not isinstance(tar, ParserTar):
            worker = get_worker_info()
            worker = worker.id if worker else None

            self.tar_obj = {worker: tarfile.open(tar, 'r')}
            self.tar = tar

            members = sorted(self.tar_obj[worker].getmembers(), key=lambda m: m.name)
            self.members_by_name = {m.name: m for m in members}
        else:
            self.members_by_name = tar.members_by_name
            self.tar = tar.archive
            self.tar_obj = {}

    def get_file(self, name):
        worker = get_worker_info()
        worker = worker.id if worker else None

        if worker not in self.tar_obj:
            self.tar_obj[worker] = tarfile.open(self.tar)

        return self.tar_obj[worker].extractfile(self.members_by_name[name])

    def __getitem__(self, index):
        path, target = self.samples[index]
        image = self.get_file(path)

        return io.BytesIO(image.read()), target

    def __del__(self):
        for obj in self.tar_obj.values():
            obj.close()

    def __getstate__(self):
        state = dict(self.__dict__)
        state['tar_obj'] = {}

        return state

    @classmethod
    def constructor(
            cls,
            labels_raw: np.ndarray,
            transform_to_label: types.FunctionType,
            tar: Union[str, os.PathLike, 'ParserTar'],
            verbose: int = 0,
            split: Union[int, float] = 0.,
        ):
        if isinstance(split, float) and split == 1.:
            raise ValueError('Using entire sample for second split is not allowed.')

        labels, nb_dropped = cls._instantiate_labels(labels_raw, transform_to_label)

        if verbose == 0:
            print(f'Dropped {nb_dropped} observations due to bad labels.')

        if split == 0:
            return cls(labels, tar, nb_dropped)

        labels_1, labels_2 = split_sample(labels, split)

        return cls(labels_1, tar), cls(labels_2, tar)


class ParserTarPredict(Parser):
    ''' Inspired by https://github.com/jotaf98/simple-tar-dataset
    '''
    def __init__(
            self,
            files: np.ndarray,
            tar: Union[str, os.PathLike, 'ParserTar'],
            ):
        super().__init__()

        self.files = files

        if not isinstance(tar, ParserTarPredict):
            worker = get_worker_info()
            worker = worker.id if worker else None

            self.tar_obj = {worker: tarfile.open(tar, 'r')}
            self.tar = tar

            members = sorted(self.tar_obj[worker].getmembers(), key=lambda m: m.name)
            self.members_by_name = {m.name: m for m in members}
        else:
            self.members_by_name = tar.members_by_name
            self.tar = tar.archive
            self.tar_obj = {}

    def get_file(self, name):
        worker = get_worker_info()
        worker = worker.id if worker else None

        if worker not in self.tar_obj:
            self.tar_obj[worker] = tarfile.open(self.tar)

        return self.tar_obj[worker].extractfile(self.members_by_name[name])

    def __getitem__(self, index):
        path = self.files[index]
        image = self.get_file(path)

        return io.BytesIO(image.read()), None # None is the "label" - which is unknown.

    def __len__(self):
        return len(self.files)

    def _filename(self, index: int, basename=False, absolute=False):
        filename = self.files[index]
        if basename:
            filename = os.path.basename(filename)
        elif not absolute:
            filename = os.path.relpath(filename, self.root)
        return filename

    def lower(self): # Hack to avoid lower casting issue in timm.data.dataset_factory pylint: disable=C0116
        return self

    def startswith(self, argument): # Hack to avoid start swith issue in timm.data.dataset_factory pylint: disable=W0613, C0116
        return False

    def __del__(self):
        for obj in self.tar_obj.values():
            obj.close()

    def __getstate__(self):
        state = dict(self.__dict__)
        state['tar_obj'] = {}

        return state


class ParserSequenceNetPredict(Parser):
    def __init__(self, files: np.ndarray):
        super().__init__()
        self.files = files

    def __getitem__(self, index):
        path = self.files[index]
        return open(path, 'rb'), None # None is the "label" - which is unknown.

    def __len__(self):
        return len(self.files)

    def _filename(self, index: int, basename=False, absolute=False):
        filename = self.files[index]
        if basename:
            filename = os.path.basename(filename)
        elif not absolute:
            filename = os.path.relpath(filename, self.root)
        return filename

    def lower(self): # Hack to avoid lower casting issue in timm.data.dataset_factory pylint: disable=C0116
        return self

    def startswith(self, argument): # Hack to avoid start swith issue in timm.data.dataset_factory pylint: disable=W0613, C0116
        return False


def setup_formatter(
        formatter_name: str,
        formatter_kwargs: Union[str, None],
        verbose: int,
        ):
    kwargs = {}

    if formatter_kwargs is not None:
        if verbose == 0:
            print(f'Formatter kwargs provided: {formatter_kwargs}.')

        for kwarg in formatter_kwargs.split(':'):
            key, val = ''.join([x for x in kwarg if x != ' ']).lower().split('=')

            assert key not in kwargs.keys()
            kwargs[key] = val

        if verbose == 0:
            print(f'Formatted formatter kwargs: {kwargs}.')

    if formatter_name in list_formatters(True):
        formatter = create_formatter(
            formatter_name, **kwargs,
            )
    else:
        raise ValueError(f'{formatter_name} not in list of available formatters {list_formatters(True)}.')

    return formatter.transform_label, formatter.clean_pred, formatter.num_classes


def _setup_sqnet_train_eval_parsers(
        data_info: Dict[str, Any],
        evalset: str,
        verbose: int,
        data_info_test: Union[Dict[str, Any], None] = None,
        ) -> Tuple[ParserSequenceNet, ParserSequenceNet]:
    labels_raw_train = prepare_labels(
        cells=data_info['cells'],
        root_labels=data_info['root_labels'],
        root_images=data_info['root_images'],
        )

    if evalset == 'test':
        assert data_info_test is not None

        if verbose == 0:
            print('Using test set for evaluation during training.')

        parser_train = ParserSequenceNet.constructor(
            labels_raw=labels_raw_train,
            transform_to_label=data_info['transform_label'],
            verbose=verbose,
            )
        parser_eval = _setup_sqnet_test_parser(data_info_test, verbose)
    elif evalset.startswith('train-split-'):
        if verbose == 0:
            print('Using a training split for evaluation during training.')

        parser_train, parser_eval = ParserSequenceNet.constructor(
            labels_raw=labels_raw_train,
            transform_to_label=data_info['transform_label'],
            verbose=verbose,
            split=float(evalset[12:]),
            )
    else:
        raise ValueError(f'evalset must be "test" or "train-split-X", got {evalset}')

    return parser_train, parser_eval


def _setup_sqnet_test_parser(data_info: dict, verbose: int) -> ParserSequenceNet:
    labels_raw_test = prepare_labels(
        cells=data_info['cells'],
        root_labels=data_info['root_labels'],
        root_images=data_info['root_images'],
        )

    parser_test = ParserSequenceNet.constructor(
        labels_raw=labels_raw_test,
        transform_to_label=data_info['transform_label'],
        verbose=verbose,
        )

    return parser_test


def _setup_sqnet_predict_parser(
        data_info: dict,
        filetypes: Optional[Union[str, List[str]]] = None,
        ):
    if filetypes is None:
        filetypes = ['jpg', 'jpeg', 'png']

    files = prepare_fnames(
        cells=data_info['cells'],
        root_images=data_info['root_images'],
        filetypes=filetypes,
        )

    parser_predict = ParserSequenceNetPredict(files)

    return parser_predict


def _locate_data(
        data_dir: str,
        split: str,
        dataset: Union[str, List[str]],
        structure: str,
        cells_subset: Optional[List[str]] = None,
        labels_subdir: Union[str, List[str]] = '',
        ) -> dict:
    if isinstance(dataset, str):
        assert dataset != ''
        dataset = [dataset]

    if isinstance(labels_subdir, str):
        if labels_subdir == '':
            labels_subdir = [labels_subdir] * len(dataset)
        else:
            labels_subdir = [labels_subdir]

    assert len(labels_subdir) == len(dataset)

    cells_labels_long = []
    cells_images_long = []

    for _dataset, _labels_subdir in zip(dataset, labels_subdir):
        if structure == 'separate':
            root_labels = os.path.join(data_dir, _dataset, 'labels', _labels_subdir, split)
        elif structure == 'nested':
            _subdir = 'test' if split == 'test' else ''
            root_labels = os.path.join(data_dir, _dataset, 'labels', _labels_subdir, _subdir)
        else:
            raise ValueError(f'dataset structure {structure} not supported')

        root_images = os.path.join(data_dir, _dataset, 'minipics')

        cells_labels = sorted(os.listdir(root_labels))
        cells_images = set(os.listdir(root_images))

        cells = [os.path.splitext(x)[0] for x in cells_labels]

        if cells_subset is not None:
            cells_subset_set = set(cells_subset)
            assert cells_subset_set.issubset(set(cells)), f'requested "{cells_subset_set}", "{cells}" available'
            # cells = cells_subset not used to ensure same sorting regardless
            # of order of args for --dataset-cells
            cells = [x for x in cells if x in cells_subset_set]

        assert set(cells).issubset(cells_images), set(cells) - cells_images

        cells_labels_long.extend([os.path.join(root_labels, c) for c in cells])
        cells_images_long.extend([os.path.join(root_images, c) for c in cells])

    cell_long = list(zip(cells_labels_long, cells_images_long))

    return {'cells': cell_long, 'root_labels': '', 'root_images': ''}


def _locate_predict_data(
        data_dir: str,
        dataset: Union[str, List[str]],
        cells_subset: Union[List[str], None] = None,
        ) -> dict:
    if isinstance(dataset, str):
        assert dataset != ''
        dataset = [dataset]

    cells_long = []

    for _dataset in dataset:
        root_images = os.path.join(data_dir, _dataset, 'minipics')
        cells = sorted(os.listdir(root_images))

        if cells_subset is not None:
            assert set(cells_subset).issubset(set(cells)), f'Requested "{cells_subset}".\n Available: "{cells}"'
            cells = [x for x in cells if x in set(cells_subset)]

        cells_long.extend([os.path.join(root_images, c) for c in cells])

    return {'cells': cells_long, 'root_images': ''}


def _check_dataset_cells(
        purpose: str,
        dataset: Union[str, List[str]],
        dataset_cells: Union[List[str], None],
        dataset_cells_eval: Union[List[str], None],
        verbose: int = 0,
        ):
    if dataset_cells is not None:
        assert isinstance(dataset, str) or len(dataset) == 1, 'only one dataset allowed when using subset of cells'
        if verbose == 0:
            if len(dataset_cells) > 10:
                expr = f'{dataset_cells[:10]} ... {dataset_cells[-10:]}'
            else:
                expr = f'{dataset_cells}'
            print(f'Using only subset of cells {expr}.')

    if purpose == 'train' and dataset_cells_eval is not None:
        assert isinstance(dataset, str) or len(dataset) == 1, 'only one dataset allowed when using subset of cells for eval while training'
        if verbose == 0:
            if len(dataset_cells) > 10:
                expr = f'{dataset_cells_eval[:10]} ... {dataset_cells_eval[10:]}'
            else:
                expr = f'{dataset_cells_eval}'
            print(f'Using only subset of cells {expr} for eval during training.')

    if purpose == 'train' and dataset_cells_eval is None and dataset_cells is not None:
        dataset_cells_eval = dataset_cells
        if verbose == 0:
            print('Requested subset of cells for train but not specified subset to use for eval: Using same subset as for train')

    return dataset_cells_eval


def gather_sqnet_arrays(
        purpose: str,
        dataset: str | list[str],
        data_dir: str,
        evalset: str = 'test',
        dataset_structure: str = 'separate',
        split: str | None = None,
        verbose: int = 0,
        dataset_cells: list[str] | None = None,
        dataset_cells_eval: list[str] | None = None,
        labels_subdir: str | list[str] = '',
        ) -> tuple[NDArray, NDArray | None]:
    split = purpose if split is None else split

    assert {purpose, split}.issubset({'train', 'test'})

    if verbose == 0:
        print(f'Setting up `SeqNet-style` dataset(s) "{dataset}" from "{data_dir}". Split: "{split}".')

    data_info = {}

    dataset_cells_eval = _check_dataset_cells(
        purpose=purpose,
        dataset=dataset,
        dataset_cells=dataset_cells,
        dataset_cells_eval=dataset_cells_eval,
        verbose=verbose,
        )

    data_info.update(_locate_data(
        data_dir,
        split,
        dataset,
        dataset_structure,
        dataset_cells,
        labels_subdir,
    ))

    labels_raw_train = prepare_labels(
        cells=data_info['cells'],
        root_labels=data_info['root_labels'],
        root_images=data_info['root_images'],
    )

    if evalset == 'test':
        data_info_test = data_info.copy()
        data_info_test.update(_locate_data(
            data_dir,
            'test',
            dataset,
            dataset_structure,
            dataset_cells_eval,
            labels_subdir,
        ))

        labels_raw_eval = prepare_labels(
            cells=data_info_test['cells'],
            root_labels=data_info_test['root_labels'],
            root_images=data_info_test['root_images'],
        )
    else:
        labels_raw_eval = None

    return labels_raw_train, labels_raw_eval


def setup_sqnet_parser(
        purpose: str,
        dataset: Union[str, List[str]],
        data_dir: str,
        formatter_name: str,
        evalset: str = 'test',
        dataset_structure: str = 'separate',
        num_classes: Union[List[int], None] = None,
        split: Union[str, None] = None,
        verbose: int = 0,
        formatter_kwargs: Union[List[str], None] = None,
        dataset_cells: Union[List[str], None] = None,
        dataset_cells_eval: Union[List[str], None] = None,
        labels_subdir: Union[str, List[str]] = '',
        ):
    """
    Set up sqnet-style parser(s) - two in the case of training, where an eval
    parser is also returned.

    Also set up formatter. Further, if num_classes not specified, use formatter
    default.

    Parameters
    ----------
    purpose : str
        The purpuse of the parser(s), one of train, test, predict.
    split : str, optional
        The dataset split, one of train, test, predict. This adds the option
        to, e.g., test on the train dataset. The default is None, in which case
        purpose is used.

    Returns
    -------
    parser : Instance of ParserSequenceNet
        The parser for creating the dataset loader.
    optional second parser : Instance of ParserSequenceNet or None
        The optional second parser (used when training) or None.
    clean_pred : FunctionType
        Function to map formatted labels back to original format.
    num_classes : List[int]
        Number of classes for each element in sequence.

    """
    split = purpose if split is None else split

    assert {purpose, split}.issubset({'train', 'test', 'predict'})
    assert not (purpose != 'predict' and split == 'predict'), f'cannot use predict dataset without labels to {purpose}'
    assert formatter_name is not None, 'must specify which formatter to use'

    if verbose == 0:
        print(f'Setting up `SeqNet-style` dataset(s) "{dataset}" from "{data_dir}". Split: "{split}".')

    data_info = {}

    data_info['transform_label'], data_info['clean_pred'], _num_classes = setup_formatter(
        formatter_name=formatter_name,
        formatter_kwargs=formatter_kwargs,
        verbose=verbose,
        )

    if num_classes is None:
        num_classes = _num_classes
        if verbose == 0:
            print(f'`--num-classes` not specified. Using formatter default: {_num_classes}')

    dataset_cells_eval = _check_dataset_cells(
        purpose=purpose,
        dataset=dataset,
        dataset_cells=dataset_cells,
        dataset_cells_eval=dataset_cells_eval,
        verbose=verbose,
        )

    if split == 'predict':
        data_info.update(_locate_predict_data(data_dir, dataset, dataset_cells))
    else: # split is either train or test here
        data_info.update(_locate_data(data_dir, split, dataset, dataset_structure, dataset_cells, labels_subdir))

    parser_eval = None
    if purpose == 'train':
        data_info_test = data_info.copy()

        if evalset == 'test':
            data_info_test.update(_locate_data(data_dir, 'test', dataset, dataset_structure, dataset_cells_eval, labels_subdir))

        parser, parser_eval = _setup_sqnet_train_eval_parsers(
            data_info=data_info,
            evalset=evalset,
            verbose=verbose,
            data_info_test=data_info_test,
            )
    elif purpose == 'test':
        parser = _setup_sqnet_test_parser(data_info, verbose)
    elif purpose == 'predict':
        parser = _setup_sqnet_predict_parser(data_info)
    else:
        raise ValueError('`purpose` must be "train", "test", or "predict"')

    return parser, parser_eval, data_info['clean_pred'], num_classes


def setup_sqnet_parser_from_db(
        formatter_name: str,
        fn_labels_train: str,
        fn_labels_eval: str | None = None,
        num_classes: Union[List[int], None] = None,
        verbose: int = 0,
        formatter_kwargs: Union[List[str], None] = None,
        ):
    """
    Set up sqnet-style parser(s) - two in the case of training, where an eval
    parser is also returned. These are based on prepared label arrays, stored
    in a data base, probably created through the `prepare_data.py`-CLI.

    Also set up formatter. Further, if num_classes not specified, use formatter
    default.

    Returns
    -------
    parser_train : Instance of ParserSequenceNetFromDB
        The parser for creating the train dataset loader.
    parser_train_eval : Instance of ParserSequenceNetFromDB
        The parser for creating the eval dataset loader.
    clean_pred : FunctionType
        Function to map formatted labels back to original format.
    num_classes : List[int]
        Number of classes for each element in sequence.

    """
    assert formatter_name is not None, 'must specify which formatter to use'

    data_info = {}

    data_info['transform_label'], data_info['clean_pred'], _num_classes = setup_formatter(
        formatter_name=formatter_name,
        formatter_kwargs=formatter_kwargs,
        verbose=verbose,
    )

    if num_classes is None:
        num_classes = _num_classes
        if verbose == 0:
            print(f'`--num-classes` not specified. Using formatter default: {_num_classes}')

    if verbose == 0:
        print(f'Connecting to "{fn_labels_train}".')

    if fn_labels_eval is not None:
        if verbose == 0:
            print(f'Connecting to "{fn_labels_eval}" for evaluation during training.')

        parser_train = ParserSequenceNetFromDB(
            fn_labels=fn_labels_train,
            transform_to_label=data_info['transform_label'],
            )
        parser_eval = ParserSequenceNetFromDB(
            fn_labels=fn_labels_eval,
            transform_to_label=data_info['transform_label'],
        )
    else:
        raise ValueError('Database approach does not handle splitting. Must specify `fn_labels_eval`')

    return parser_train, parser_eval, data_info['clean_pred'], num_classes


def _grab_predict_folders(req_folders: list, on_subfolders: bool):
    unpacked_folders = []

    for tarball in [x for x in req_folders if x[-6:] == 'tar.gz']:
        indir, fname = os.path.split(tarball)
        outdir = os.path.join(indir, fname[:-7])
        assert not os.path.isdir(outdir), outdir
        print(f'Unpacking "{tarball}" as "{outdir}".')
        shutil.unpack_archive(tarball, indir)
        unpacked_folders.append(outdir)

    folders = [x for x in req_folders if x[-6:] != 'tar.gz'] + unpacked_folders

    if on_subfolders:
        for folder in folders:
            subfolders = [os.path.join(folder, x) for x in os.listdir(folder)]
            subfolders = [x for x in subfolders if os.path.isdir(x)]
            folders.extend(subfolders)

    return folders, unpacked_folders


def setup_sqnet_parser_predict_folders(
        formatter_name: str,
        predict_folders: List[str],
        predict_on_subfolders: bool,
        num_classes: Union[List[int], None] = None,
        verbose: int = 0,
        formatter_kwargs: Union[List[str], None] = None,
        ):
    _, clean_pred, _num_classes = setup_formatter(
        formatter_name=formatter_name,
        formatter_kwargs=formatter_kwargs,
        verbose=verbose,
        )
    folders, unpacked_folders = _grab_predict_folders(
        predict_folders, predict_on_subfolders,
        )

    data_info = {'cells': folders, 'root_images': ''}

    if num_classes is None:
        num_classes = _num_classes
        if verbose == 0:
            print(f'`--num-classes` not specified. Using formatter default: {_num_classes}')

    parser = _setup_sqnet_predict_parser(data_info)

    return parser, clean_pred, unpacked_folders, num_classes


def locate_data_tarball(
        data_dir: Union[str, os.PathLike],
        split: str,
        dataset: str,
        structure: str,
        tar_names: List[str],
        cells_subset: Optional[List[str]] = None,
        labels_subdir: Union[str, List[str]] = '',
        ) -> Dict[str, Union[str, List[Tuple[str, str]]]]:
    if not isinstance(dataset, str):
        raise ValueError(f'dataset must be str, god {dataset}')

    if isinstance(labels_subdir, list):
        if len(labels_subdir) != 1:
            raise ValueError('cannot specify multiple labels_subdir, as dataset is str')

        labels_subdir = labels_subdir[0]

    if structure == 'separate':
        root_labels = os.path.join(data_dir, dataset, 'labels', labels_subdir, split)
    elif structure == 'nested':
        _subdir = 'test' if split == 'test' else ''
        root_labels = os.path.join(data_dir, dataset, 'labels', labels_subdir, _subdir)
    else:
        raise ValueError(f'dataset structure {structure} not supported')

    cells_labels = sorted([os.path.splitext(x)[0] for x in os.listdir(root_labels)])
    cells_images = set(os.path.dirname(x) for x in tar_names) - set([''])

    if cells_subset is not None:
        cells_subset_set = set(cells_subset)

        if not cells_subset_set.issubset(set(cells_labels)):
            raise ValueError(f'requested "{cells_subset_set}", but only "{cells_labels}" available (for labels)')

        # cells = cells_subset not used to ensure same sorting regardless
        # of order of args for --dataset-cells
        cells_labels = [x for x in cells_labels if x in cells_subset_set]

    if not set(cells_labels).issubset(cells_images):
        raise ValueError(f'requested "{cells_subset}", but only "{cells_images}" available (for images)')

    cells = [(os.path.join(root_labels, x), x) for x in cells_labels]

    return {'cells': cells, 'root_labels': '', 'root_images': ''}


def locate_predict_data_tarball(
        tar_names: List[str],
        cells_subset: Union[List[str], None] = None,
        ) -> Dict[str, List[str]]:
    cells = sorted(set(os.path.dirname(x) for x in tar_names))

    if cells_subset is not None:
        if not set(cells_subset).issubset(cells):
            raise ValueError(f'requested cells {cells_subset}, but only {cells} available')

        cells = cells_subset

    return {'cells': cells}


def setup_tarball_train_eval_parsers(
        data_info: Dict[str, Any],
        evalset: str,
        tarball: str,
        tar_names: List[str],
        verbose: int = 0,
        data_info_test: Union[str, None] = None,
        ):
    labels_raw_train = prepare_labels_tarball(
        cells=data_info['cells'],
        tar_fnames_set=set(tar_names),
        )

    if evalset == 'test':
        if data_info_test is None:
            raise ValueError('Must specify data_info_test if evalset is test')

        if verbose == 0:
            print('Using test set for evaluation during training.')

        parser_train = ParserTar.constructor(
            labels_raw=labels_raw_train,
            transform_to_label=data_info['transform_label'],
            tar=tarball,
            verbose=verbose,
            )
        parser_eval = setup_tarball_test_parser(
            data_info=data_info_test,
            tarball=tarball,
            tar_names=tar_names,
            verbose=verbose,
            )
    elif evalset.startswith('train-split-'):
        if verbose == 0:
            print('Using a training split for evaluation during training.')

        parser_train, parser_eval = ParserTar.constructor(
            labels_raw=labels_raw_train,
            transform_to_label=data_info['transform_label'],
            tar=tarball,
            verbose=verbose,
            split=float(evalset[12:]),
            )
    else:
        raise ValueError(f'evalset must be "test" or "train-split-X", got {evalset}')

    return parser_train, parser_eval


def setup_tarball_test_parser(
        data_info: Dict[str, Any],
        tarball: Union[str, os.PathLike],
        tar_names: List[Union[str, os.PathLike]],
        verbose: int = 0,
        ):
    labels_raw_test = prepare_labels_tarball(
        cells=data_info['cells'],
        tar_fnames_set=set(tar_names),
        )

    parser_test = ParserTar.constructor(
        labels_raw=labels_raw_test,
        transform_to_label=data_info['transform_label'],
        tar=tarball,
        verbose=verbose,
        )

    return parser_test


def setup_tarball_predict_parser(
        data_info: dict,
        tarball: Union[str, os.PathLike],
        tar_names: List[Union[str, os.PathLike]],
        filetypes: Optional[Union[str, List[str]]] = None,
        ):
    if filetypes is None:
        filetypes = ['jpg', 'jpeg', 'png']

    files = prepare_fnames_tarball(
        cells=data_info['cells'],
        tar_names=tar_names,
        filetypes=filetypes,
        )

    parser_predict = ParserTarPredict(
        files=files,
        tar=tarball,
        )

    return parser_predict


def setup_tarball_parser(
        purpose: str,
        dataset: Union[str, List[str]],
        data_dir: str,
        formatter_name: str,
        evalset: str = 'test',
        dataset_structure: str = 'separate',
        num_classes: Union[List[int], None] = None,
        split: Union[str, None] = None,
        verbose: int = 0,
        formatter_kwargs: Union[List[str], None] = None,
        dataset_cells: Union[List[str], None] = None,
        dataset_cells_eval: Union[List[str], None] = None,
        labels_subdir: Union[str, List[str]] = '',
        ):
    """
    Set up sqnet-style parser(s) - two in the case of training, where an eval
    parser is also returned, where images are stored in one/multiple tarball(s)

    Also set up formatter. Further, if num_classes not specified, use formatter
    default.

    """
    split = purpose if split is None else split

    if not {purpose, split}.issubset({'train', 'test', 'predict'}):
        raise ValueError('purpose and split must be train, test, or predict, got {purpose} and {split}')

    if purpose != 'predict' and split == 'predict':
        raise ValueError(f'cannot use predict dataset without labels to {purpose}')

    if formatter_name is None:
        raise ValueError('must specify which formatter to use, got formatter_name of None')

    if isinstance(dataset, list):
        if not len(dataset) == 1:
            raise ValueError(f'tarball image structure does not yet support multiple datasets {dataset}')

        dataset = dataset[0]

    if not isinstance(dataset, str):
        raise ValueError(f'dataset must be str or one-element list with a str, got {dataset}')

    if verbose == 0:
        print(f'Setting up `SeqNet-style` tarball dataset(s) "{dataset}" from "{data_dir}". Split: "{split}".')

    data_info = {}

    data_info['transform_label'], data_info['clean_pred'], _num_classes = setup_formatter(
        formatter_name=formatter_name,
        formatter_kwargs=formatter_kwargs,
        verbose=verbose,
        )

    if num_classes is None:
        num_classes = _num_classes
        if verbose == 0:
            print(f'`--num-classes` not specified. Using formatter default: {_num_classes}')

    dataset_cells_eval = _check_dataset_cells(
        purpose=purpose,
        dataset=dataset,
        dataset_cells=dataset_cells,
        dataset_cells_eval=dataset_cells_eval,
        verbose=verbose,
        )

    tarball = os.path.join(data_dir, dataset, 'minipics.tar')

    with tarfile.open(tarball, 'r') as tar:
        tar_names = tar.getnames() # names of images in tar

    if split == 'predict':
        data_info.update(locate_predict_data_tarball(
            tar_names=tar_names,
            cells_subset=dataset_cells,
            ))
    else: # split is either train or test here
        data_info.update(locate_data_tarball(
            data_dir=data_dir,
            split=split,
            dataset=dataset,
            structure=dataset_structure,
            tar_names=tar_names,
            cells_subset=dataset_cells,
            labels_subdir=labels_subdir,
            ))

    parser_eval = None

    if purpose == 'train':
        data_info_test = data_info.copy()

        if evalset == 'test':
            data_info_test.update(locate_data_tarball(
                data_dir=data_dir,
                split='test',
                dataset=dataset,
                structure=dataset_structure,
                tar_names=tar_names,
                cells_subset=dataset_cells_eval,
                labels_subdir=labels_subdir,
                ))

        parser, parser_eval = setup_tarball_train_eval_parsers(
            data_info=data_info,
            evalset=evalset,
            tarball=tarball,
            tar_names=tar_names,
            verbose=verbose,
            data_info_test=data_info_test,
            )
    elif purpose == 'test':
        parser = setup_tarball_test_parser(
            data_info=data_info,
            tarball=tarball,
            tar_names=tar_names,
            verbose=verbose,
            )
    elif purpose == 'predict':
        parser = setup_tarball_predict_parser(
            data_info=data_info,
            tarball=tarball,
            tar_names=tar_names,
            )

    return parser, parser_eval, data_info['clean_pred'], num_classes
