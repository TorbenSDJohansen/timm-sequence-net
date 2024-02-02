"""
@author: tsdj

"""


import math
import warnings

from functools import partial
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np

from numpy.typing import NDArray
from torch.utils import data

has_imutils = False # pylint: disable=C0103
try:
    import imutils
    has_imutils = True # pylint: disable=C0103
except ImportError:
    pass

has_cv2 = False # pylint: disable=C0103
try:
    import cv2
    has_cv2 = True # pylint: disable=C0103
except ImportError:
    pass


class AbstractMontageMaker:
    """
    Abstract class for constructing montages of images with predictions,
    including the "certainty" (i.e., sequence probability), and optionally the
    labels/targets.

    All subclasses must implement the `load_image` method.

    Parameters
    ----------
    sample_size : int
        Sample size, i.e., length of dataset, used to draw indexes to load.
    im_shape : Tuple[int. int]
        The image shape, importantly this needs to be passed in cv2 format,
        i.e. 2-tuple of elements (width, height). Images are loaded and then
        reshaped to this size.
    preds : np.ndarray
        Predictions of shape (n, k), where k may even not exist, i.e. shape
        (n,) is allowed. The default is None, since montages may be made even
        when predictions are not available.
    seq_prob : np.ndarray
        Shape (n,) of seauence probabilities. The default is None, since
        montages may be made even when certainties are not available.
    targets : np.ndarray, optional
        Labels of shape (n, k), where k may even not exist, i.e. shape (n,) is
        allowed. The default is None, since montages may be made even when
        labels are not available.

    """

    MIN_H = 50
    TARGET_W = 200

    def __init__( # pylint: disable=R0913
            self,
            sample_size: int,
            im_shape: Tuple[int, int],
            preds: Optional[NDArray[np.object_]] = None,
            seq_prob: Optional[NDArray[np.float32 | np.float64]] = None,
            targets: Optional[NDArray[np.object_]] = None,
            ):
        self.sample_size = sample_size
        self.im_shape = im_shape

        self.targets = targets
        self.preds = preds
        self.seq_prob = seq_prob

        self.check_input()

    def check_input(self):
        if not has_cv2:
            raise ImportError('cannot create montages without cv2 installed')

        if not has_imutils:
            raise ImportError('cannot create montages without imutils installed')

        for arr in (self.preds, self.seq_prob, self.targets):
            if arr is not None:
                if len(arr) != self.sample_size:
                    raise ValueError(f'array with shape {arr.shape} does not match sample size {self.sample_size}')

    def load_image(self, index: int) -> np.ndarray:
        raise NotImplementedError

    def prepare_images(self, idxs) -> List[np.ndarray]:
        ''' Prepare list of np.ndarrays with prepared images; prepared here
        refers to properly resized, and added a box with text with information
        on 0-3 of label, prediction, and seq. prob.

        '''
        prepared_images = []

        for idx in idxs:
            # Important to palce `self.load_image` call before retrieving label
            # etc., as the call may be used to populate, e.g., `self.targets`
            image = self.load_image(idx)

            if self.targets is not None:
                target = ''.join(('Label: ', self.targets[idx]))
            else:
                target = 'Label: not available'

            if self.preds is not None:
                pred = ''.join(('Prediction: ', self.preds[idx]))
            else:
                pred = 'Prediction: not available'

            if self.seq_prob is not None:
                certainty = f'Certainty: {round(self.seq_prob[idx] * 100, 1)}%.'
            else:
                certainty = 'Certainty: not available'

            image = cv2.resize(image, self.im_shape) # pylint: disable=E1101

            if image.shape[0] < self.MIN_H:
                delta = self.MIN_H - image.shape[0]
                delta_top = math.floor(delta / 2)
                delta_bot = math.ceil(delta / 2)
                image = cv2.copyMakeBorder(image, delta_top, delta_bot, 0, 0, cv2.BORDER_CONSTANT) # pylint: disable=E1101

            mask = 0.5 * np.ones((image.shape[0], self.TARGET_W, image.shape[2]))
            cv2.putText(mask, target, (5, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1, cv2.LINE_AA) # pylint: disable=E1101
            cv2.putText(mask, pred, (5, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1, cv2.LINE_AA) # pylint: disable=E1101
            cv2.putText(mask, certainty, (5, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.4, 0, 1, cv2.LINE_AA) # pylint: disable=E1101

            image = np.concatenate((image, mask), axis=1)
            image = cv2.copyMakeBorder(image, 5, 5, 5, 5, cv2.BORDER_CONSTANT) # pylint: disable=E1101
            image *= 255

            prepared_images.append(image)

        return prepared_images

    def build_simple_montage(self, shape: Tuple[int, int]) -> np.ndarray:
        """
        Construct a montage of images with predictions, certainties, and, if
        available, labels.

        Parameters
        ----------
        shape : tuple
            The shape of the montage. The first element is the number of
            columns of the montage and the second element is the number of rows
            of the montage.

        Returns
        -------
        montage : np.ndarray
            Montage of images with predictions, certainties, and, if available,
            labels.

        """
        nb_images = np.prod(np.array(shape)) # explicit type cast for static analysis

        assert len(shape) == 2

        idxs = np.random.choice(np.array(range(self.sample_size)), nb_images, False)
        prepared_images = self.prepare_images(idxs)

        montage = imutils.build_montages(
            prepared_images,
            (2 * self.im_shape[0] + 10, self.im_shape[1] + 10),
            shape,
            )[0]

        return montage

    def build_correct_incorrect_montage(self, nb_each: int) -> np.ndarray:
        """
        Construct a montage of images with predictions, certainties, and
        labels. The montage will have two columns, the first of which contain
        correct predictions and the second of which contain incorrect
        predicitons. Method may only be called if labels/targets has been
        passed to the constructor.

        Parameters
        ----------
        nb_each : int
            Number of rows of the montage, i.e. how many correct and incorrect
            predictions are shown.

        Returns
        -------
        montage : np.ndarray
            Montage of images with predictions, certainties, and labels.

        """
        assert self.targets is not None

        is_equal = self.targets == self.preds

        if len(is_equal.shape) == 1:
            is_equal = is_equal.reshape(-1, 1)

        correct = np.prod(is_equal, axis=1)

        default_to_simple_montage = False

        if sum(correct == 1) < nb_each:
            warnings.warn(f'Not enough correct predictions ({sum(correct == 1)} < {nb_each})')
            default_to_simple_montage = True
        if sum(correct == 0) < nb_each:
            warnings.warn(f'Not enough incorrect predictions ({sum(correct == 0)} < {nb_each})')
            default_to_simple_montage  = True

        if default_to_simple_montage:
            warnings.warn('Default to simple montage instead of correct/incorrect')
            return self.build_simple_montage((2, nb_each))

        good_idxs = np.random.choice(np.where(correct == 1)[0], nb_each, False)
        bad_idxs = np.random.choice(np.where(correct == 0)[0], nb_each, False)

        idxs = [x for t in zip(good_idxs, bad_idxs) for x in t]

        prepared_images = self.prepare_images(idxs)

        montage = imutils.build_montages(
            prepared_images,
            (2 * self.im_shape[0] + 10, self.im_shape[1] + 10),
            (2, nb_each),
            )[0]

        return montage


class MontageMakerFromFiles(AbstractMontageMaker):
    def __init__( # pylint: disable=R0913
            self,
            files: NDArray[np.object_],
            im_shape: Tuple[int, int],
            preds: Optional[NDArray[np.object_]] = None,
            seq_prob: Optional[NDArray[np.float32 | np.float64]] = None,
            targets: Optional[NDArray[np.object_]] = None,
            ):
        super().__init__(
            sample_size=len(files),
            im_shape=im_shape,
            preds=preds,
            seq_prob=seq_prob,
            targets=targets,
            )
        self.files = files

    def load_image(self, index: int) -> np.ndarray:
        return cv2.imread(self.files[index]) / 255.0


class MontageMaker(MontageMakerFromFiles):
    def __init__( # pylint: disable=R0913
            self,
            files: NDArray[np.object_],
            im_shape: Tuple[int, int],
            preds: Optional[NDArray[np.object_]] = None,
            seq_prob: Optional[NDArray[np.float32 | np.float64]] = None,
            targets: Optional[NDArray[np.object_]] = None,
            ):
        warning_str = '''
        Use of MontageMaker is depreceated and will be removed in a future
        version or potentially re-made without backwards compatibility.
        '''
        warning_str = ' '.join(warning_str.split('\n')).strip()
        warning_str = ' '.join(warning_str.split())
        warnings.warn(warning_str, DeprecationWarning)

        super().__init__(
            files=files,
            im_shape=im_shape,
            preds=preds,
            seq_prob=seq_prob,
            targets=targets,
            )


class MontageMakerFromDataset(AbstractMontageMaker):
    warning_str_synth_ds = '''
    Creation of montage from SynthDataset will not result in matching images
    and labels or predictions. Use MontageMakerFromSyntheticDatasetLoader
    instead.
    '''
    warning_str_synth_ds = ' '.join(warning_str_synth_ds.split('\n')).strip()
    warning_str_synth_ds = ' '.join(warning_str_synth_ds.split())

    def __init__( # pylint: disable=R0913
            self,
            dataset: data.Dataset,
            im_shape: Tuple[int, int],
            preds: Optional[NDArray[np.object_]] = None,
            seq_prob: Optional[NDArray[np.float32 | np.float64]] = None,
            targets: Optional[NDArray[np.object_]] = None,
            ):
        super().__init__(
            sample_size=len(dataset),
            im_shape=im_shape,
            preds=preds,
            seq_prob=seq_prob,
            targets=targets,
            )
        self.dataset = dataset
        self.raise_warning_if_synth_dataset()

    def raise_warning_if_synth_dataset(self):
        if hasattr(self.dataset, 'is_synth_dataset') and self.dataset.is_synth_dataset:
            warnings.warn(self.warning_str_synth_ds)

    def load_image(self, index: int) -> np.ndarray:
        image, _ = self.dataset[index]

        image = np.transpose(image, (1, 2, 0))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        image = image / 255.0

        return image


class MontageMakerFromDatasetReplaceTargets(MontageMakerFromDataset):
    ''' Populate targets as `self.load_image` is called, to allow initial_log
    to work with SynthDataset. Note that this class is built for initial_log
    purpose, and thus does not support providing predictions or probabilities.

    '''
    def __init__( # pylint: disable=R0913
            self,
            dataset: data.Dataset,
            im_shape: Tuple[int, int],
            clean_pred: Callable,
            ):
        super().__init__(
            dataset=dataset,
            im_shape=im_shape,
            preds=None,
            seq_prob=None,
            targets=np.array([''] * len(dataset), dtype=object),
            )
        self.clean_pred = clean_pred

    def raise_warning_if_synth_dataset(self):
        pass # Built to work with SynthDataset

    def load_image(self, index: int) -> np.ndarray:
        image, target = self.dataset[index]

        image = np.transpose(image, (1, 2, 0))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        image = image / 255.0

        self.targets[index] = self.clean_pred(target)

        return image


class RecallDataset:
    ''' To match images and labels, save image each time an image/label-pair is
    requested. Then possible to create proper match of image and label by using
    index, even if SynthDataset.

    '''
    def __init__(
            self,
            dataset: data.Dataset,
            nb_samples: int,
            ):
        self.dataset = dataset
        self.parser = self.dataset.parser
        self.nb_samples = nb_samples
        self.memory_images = {}

    def __len__(self):
        return self.nb_samples

    def __getitem__(self, index: int):
        image, target = self.dataset[index]
        self.memory_images[index] = image

        return image, target


class MontageMakerFromSyntheticDatasetLoader(AbstractMontageMaker):
    ''' For synthetic dataset, need to predict on a loader with underlying
    dataset able to store images to match image/label-pairs.

    '''
    nb_samples = 512

    def __init__( # pylint: disable=R0913
            self,
            loader: Iterable,
            im_shape: Tuple[int, int],
            clean_pred: Callable,
            create_loader: Callable,
            predict_fn: Callable,
            ):
        if not (hasattr(loader.dataset, 'is_synth_dataset') and loader.dataset.is_synth_dataset):
            raise TypeError("Loader's underlying dataset must be SynthDataset")

        # Make sure not to reach OOM error if self.nb_samples too large
        self.nb_samples = min(self.nb_samples, loader.loader.batch_size)

        # Make sure images from loader are stored
        self.dataset = RecallDataset(loader.dataset, self.nb_samples)
        self.loader = create_loader(
            self.dataset,
            num_workers=0, # To correctly populate self.dataset.memory_images
            persistent_workers=False, # since num_workers=0
            )

        preds, seq_prob, _, labels, _ = predict_fn(loader=self.loader)

        clean_pred_accept_all = partial(clean_pred, assert_consistency=False)
        preds_clean = np.array(list(map(clean_pred_accept_all, preds)))
        labels_clean = np.array(list(map(clean_pred, labels.astype(int))))

        super().__init__(
            sample_size=self.nb_samples,
            im_shape=im_shape,
            preds=preds_clean,
            seq_prob=seq_prob,
            targets=labels_clean,
            )

    def load_image(self, index: int) -> np.ndarray:
        image = self.dataset.memory_images[index]

        image = np.transpose(image, (1, 2, 0))
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        image = image / 255.0

        return image


def create_montage_maker(
        montage_maker_type: str,
        im_shape: Tuple[int, int],
        files: Optional[np.ndarray] = None,
        dataset: Optional[data.Dataset] = None,
        loader: Optional[Iterable] = None,
        files_and_dataset_setup_args: Optional[Dict[str, NDArray]] = None,
        loader_setup_args: Optional[Dict[str, Callable]] = None,
        ):
    """
    Helper function to create montage maker as based on whether parser/dataset
    are based on raw image files, .tar, synthetic, etc., and on whether used
    due to --initial-log where predictions are not included or whether
    predictions (and probabilities) should be included.

    One of `files`, `dataset`, and `loader` must be specified. Which depends on
    choice of `montage_maker_type`.

    The function's return will be an instance of a child class of
    AbstractMontageMaker with two notable methods:
        1) `build_simple_montage`: Construct a montage of images with
        predictions, certainties, and, if available, labels.
        2) `build_correct_incorrect_montage`: Construct a montage of images
        with predictions, certainties, and labels. The montage will have two
        columns, the first of which contain correct predictions and the second
        of which contain incorrect predicitons. Method may only be called if
        labels/targets has been passed to the constructor.

    Parameters
    ----------
    montage_maker_type : str
        Type of montage_maker to create. Will differ based on whether parser/
        dataset are based on raw image files, .tar, synthetic, etc., and on
        whether used due to --initial-log where predictions are not included or
        whether predictions (and probabilities) should be included.
    im_shape : Tuple[int, int]
        Target image width and height.
    files : np.ndarray, optional
        Array of image file names with full path. The default is None.
    dataset : data.Dataset, optional
        Dataset (torch.utils.data.Dataset). The default is None.
    loader : Iterable, optional
        Loader of a dataset (torch.utils.data.Dataset). The default is None.
    files_and_dataset_setup_args : Dict[str, np.ndarray], optional
        Dictionary with (up to) three key-value pairs, with the keys string and
        all values np.ndarrays. Keys are "preds", "seq_prob", and "targets".
        The default is None.
    loader_setup_args : Dict[str, Callable], optional
        DESCRIPTION. The default is None.

    Raises
    ------
    TypeError
        If the required (depending on `montage_maker_type`) instance of `files`,
        `dataset`, or `loader` does not match required type.
    ValueError
        If non-valid value for `montage_maker_type` is used.

    Returns
    -------
    AbstractMontageMaker
        Instance of child class of AbstractMontageMaker.

    """
    if montage_maker_type == 'files':
        if not isinstance(files, np.ndarray):
            raise TypeError(f'Files must be np.ndarray, got {type(files)}')

        return MontageMakerFromFiles(
            files=files,
            im_shape=im_shape,
            **files_and_dataset_setup_args,
            )

    if montage_maker_type == 'dataset':
        if not isinstance(dataset, data.Dataset):
            raise TypeError(f'dataset must be torch.utils.data.Dataset, got {type(dataset)}')

        return MontageMakerFromDataset(
            dataset=dataset,
            im_shape=im_shape,
            **files_and_dataset_setup_args,
            )

    if montage_maker_type == 'synth':
        if not (hasattr(loader.dataset, 'is_synth_dataset') and loader.dataset.is_synth_dataset):
            raise TypeError(f'Underlying dataset of loader must be SynthDataset, got {type(dataset.loader)}')

        return MontageMakerFromSyntheticDatasetLoader(
            loader=loader,
            im_shape=im_shape,
            **loader_setup_args,
            )

    if montage_maker_type == 'initial-log':
        if not isinstance(dataset, data.Dataset):
            raise TypeError(f'dataset must be torch.utils.data.Dataset, got {type(dataset)}')

        return MontageMakerFromDatasetReplaceTargets(
            dataset=dataset,
            im_shape=im_shape,
            clean_pred=loader_setup_args['clean_pred'],
            )

    raise ValueError(f'montage_maker_type {montage_maker_type} does not match any cases')
