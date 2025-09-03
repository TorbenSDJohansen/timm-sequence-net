# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""



from typing import Callable

import torch

import numpy as np

from torch import nn, Tensor

has_matplotlib = False # pylint: disable=C0103
try:
    from matplotlib import pyplot as plt
    has_matplotlib = True # pylint: disable=C0103
except ImportError:
    pass


@torch.no_grad()
def predict_sequence( # pylint: disable=R0914, R0912
        model,
        loader: torch.utils.data.DataLoader,
        retrieve_labels: bool,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | list]:
    """
    Obtain the predictions of a model on a dataset as well as the estimated
    probabilities of the entire sequence (assuming independence, i.e. estimated
    as the product on token probabilities). Iterates over batches of a data
    loader and allows for device management.

    Parameters
    ----------
    model : torch.nn.Module
        Neural network model.
    loader : torch.utils.data.DataLoader
        DataLoader to iterate over for batches.
    retrieve_labels : bool
        Whether to retrieve the labels from the DataLoader. Note that these may
        not always exist, hence the option NOT to retrieve labels.

    Returns
    -------
    preds : np.ndarray
        Array of shape (number of observations, length of sequence) with the
        predictions for each element in each sequence.
    seq_prob : np.ndarray
        Array of shape (number of observations,) with the estimated certainty
        of the specific prediction, calculated as the product of the
        certainties of the predictions of the individual elements of the
        sequence.
    files : np.ndarray
        Array of shape (number of observations,) with the filenames, including
        the full path to the file.
    labels : np.ndarray or empty list
        Array of shape (number of observations,) with labels or, provided
        `retrieve_labels` is False, an empty list.
    digit_probs : np.ndarray
        Array of shape (number of observations, length of sequence) with the
        predicted probabilities for each element in each sequence.

    """
    if not isinstance(loader.sampler, torch.utils.data.sampler.SequentialSampler):
        raise TypeError('Loader of type {type(loader.sampler)} is not instance of torch.utils.data.sampler.SequentialSampler')

    if model.training:
        raise ValueError('Model is in training mode')

    probabilities = []
    labels = []

    if hasattr(loader.dataset.reader, 'files'):
        files = loader.dataset.reader.files
    else:
        files = loader.dataset.reader.samples[:, 0]

    for batch_idx, batch in enumerate(loader, start=1):
        if batch_idx % 10 == 0:
            print(f'Predicting on batch {batch_idx} of {len(loader)}.')

        yhat_batch = model(batch[0])
        prob = [torch.nn.functional.softmax(x, dim=1) for x in yhat_batch]
        probabilities.append([p.cpu().detach().numpy() for p in prob])

        if retrieve_labels:
            labels.append(batch[1].cpu().numpy())

    probabilities_flat = [np.concatenate(
        [probabilities[i][j] for i in range(len(probabilities))]
        ) for j in range(len(probabilities[0]))]

    preds = np.c_[[np.argmax(p, axis=1) for p in probabilities_flat]].T
    digit_probs = np.c_[[np.max(p, axis=1) for p in probabilities_flat]].T
    seq_prob = np.prod(digit_probs, axis=1)

    if retrieve_labels:
        labels = np.concatenate(labels)

    return preds, seq_prob, files, labels, digit_probs


@torch.no_grad()
def predict_sequence_v2( # pylint: disable=R0913, R0914
        model: torch.nn.Module,
        loader: torch.utils.data.DataLoader,
        amp_autocast: type,
        no_prefetcher: bool,
        channels_last: bool,
        retrieve_labels: bool = False,
        retrieve_all_probs: bool = False,
        ):
    """
    Obtain the predictions of a model on a dataset as well as the estimated
    probabilities of the entire sequence (assuming independence, i.e. estimated
    as the product of token probabilities). Iterates over batches of a data
    loader.

    Parameters
    ----------
    model : torch.nn.Module
        Neural network model.
    loader : torch.utils.data.DataLoader
        DataLoader to iterate over for batches.
    amp_autocast : type
        Type of AMP to use (can be no AMP).
    no_prefetcher : bool
        Whether loader uses prefetcher.
    channels_last : bool
        Whether to use channels last layout (C H W -> H W C).
    retrieve_labels : bool
        Whether to retrieve the labels from the DataLoader. Note that these may
        not always exist, hence the option NOT to retrieve labels. The default
        is False.
    retrieve_all_probs : bool
        Whether to retrieve probabilities/certainties of each candidate element
        at each step of the sequence.

    Returns
    -------
    preds : np.ndarray
        Array of shape (number of observations, length of sequence) with the
        predictions for each element in each sequence.
    seq_prob : np.ndarray
        Array of shape (number of observations,) with the estimated certainty
        of the specific prediction, calculated as the product of the
        certainties of the predictions of the individual elements of the
        sequence.
    files : np.ndarray
        Array of shape (number of observations,) with the filenames, including
        the full path to the file.
    labels : np.ndarray or empty list
        Array of shape (number of observations,) with labels or, provided
        `retrieve_labels` is False, an empty list.
    token_probs : Union[np.ndarray, Dict[str, np.ndarray]]
        Array of shape (number of observations, length of sequence) with the
        predicted probabilities for each element in each sequence.
        Optionally, if `retrieve_all_probs=True`, dictionary with keys "max"
        and "full", with associated values original `token_probs` and List of
        length equal to sequence length, with each element i of shape
        batch-size x nb-tokens(i), which may differ for different j != i,
        respectively

    """
    probabilities = []
    labels = []

    if hasattr(loader.dataset.reader, 'files'):
        files = loader.dataset.reader.files
    else:
        files = loader.dataset.reader.samples[:, 0]

    for batch_idx, (image, target) in enumerate(loader, start=1):
        if batch_idx % 10 == 0 or batch_idx == 1:
            print(f'Predicting on batch {batch_idx} of {len(loader)}.')

        if no_prefetcher:
            target = target.cuda()
            image = image.cuda()

        if channels_last:
            image = image.contiguous(memory_format=torch.channels_last) # pylint: disable=E1101

        with amp_autocast():
            output = model(image)

        prob = [torch.nn.functional.softmax(x, dim=1) for x in output]
        probabilities.append([p.cpu().detach().numpy() for p in prob])

        if retrieve_labels:
            labels.append(target.cpu().numpy())

    probabilities_flat = [np.concatenate(
        [probabilities[i][j] for i in range(len(probabilities))]
        ) for j in range(len(probabilities[0]))]

    preds = np.c_[[np.argmax(p, axis=1) for p in probabilities_flat]].T
    token_probs = np.c_[[np.max(p, axis=1) for p in probabilities_flat]].T
    seq_prob = np.prod(token_probs, axis=1)

    if retrieve_labels:
        labels = np.concatenate(labels)

    if retrieve_all_probs:
        token_probs = {'max': token_probs, 'full': probabilities_flat}

    return preds, seq_prob, files, labels, token_probs


class PredictSequenceAR: # pylint: disable=R0903
    """ Setup for auto-regressive sequence prediction using specified decoder.

    Parameters
    ----------
    decoder : Callable
        Specified decoder scheme (e.g., greedy, beam), passes as callable.
    decoder_is_elementwise : bool
        If True, indicates that the decoder only works on batch size 1, and
        that decoding therefore needs to happen image by image rather than on a
        batch of images at once. Otherwise indicates that decoder can work on
        an entire batch of images at once.

    """
    def __init__(self, decoder: Callable, decoder_is_elementwise: bool = True):
        self.decoder = decoder
        self.decoder_is_elementwise = decoder_is_elementwise

        if self.decoder_is_elementwise:
            self.decode_batch = self._decode_batch_elementwise
        else:
            self.decode_batch = self._decode_batch_batchwise

    def _decode_batch_elementwise(self, model: nn.Module, image: Tensor):
        batch_preds = []
        batch_probs = []

        for i in range(image.shape[0]):
            pred, prob = self.decoder(
                model=model,
                image=image[i:(i + 1)],
                )
            pred = pred.cpu().numpy()
            prob = prob.cpu().numpy()

            batch_preds.append(pred)
            batch_probs.append(prob)

        batch_preds = np.concatenate(batch_preds, axis=0)
        batch_probs = np.concatenate(batch_probs, axis=0)

        return batch_preds, batch_probs

    def _decode_batch_batchwise(self, model: nn.Module, image: Tensor):
        batch_preds, batch_probs = self.decoder(model=model, image=image)

        batch_preds = batch_preds.cpu().numpy()
        batch_probs = batch_probs.cpu().numpy()

        return batch_preds, batch_probs

    @torch.no_grad()
    def __call__( # pylint: disable=R0913, R0914
            self,
            model: torch.nn.Module,
            loader: torch.utils.data.DataLoader,
            amp_autocast: type,
            no_prefetcher: bool,
            channels_last: bool,
            retrieve_labels: bool = False,
            retrieve_all_probs: bool = False,
            ):
        """
        Obtain the predictions of a model on a dataset as well as the estimated
        probabilities of the entire sequence (assuming independence, i.e.
        estimated as the product of token probabilities). Iterates over batches
        of a data loader. Obtains predictions in an auto-regressive way using,
        e.g., greedy or beam search decoding.

        Parameters
        ----------
        model : torch.nn.Module
            Neural network model.
        loader : torch.utils.data.DataLoader
            DataLoader to iterate over for batches.
        amp_autocast : type
            Type of AMP to use (can be no AMP).
        no_prefetcher : bool
            Whether loader uses prefetcher.
        channels_last : bool
            Whether to use channels last layout (C H W -> H W C).
        retrieve_labels : bool
            Whether to retrieve the labels from the DataLoader. Note that these may
            not always exist, hence the option NOT to retrieve labels. The default
            is False.
        retrieve_all_probs : bool
            Whether to retrieve probabilities/certainties of each candidate
            element at each step of the sequence.

        Returns
        -------
        preds : np.ndarray
            Array of shape (number of observations, length of sequence) with the
            predictions for each element in each sequence.
        seq_prob : np.ndarray
            Array of shape (number of observations,) with the estimated certainty
            of the specific prediction, calculated as the product of the
            certainties of the predictions of the individual elements of the
            sequence.
        files : np.ndarray
            Array of shape (number of observations,) with the filenames, including
            the full path to the file.
        labels : np.ndarray or empty list
            Array of shape (number of observations,) with labels or, provided
            `retrieve_labels` is False, an empty list.
        token_probs : np.ndarray
            Array of shape (number of observations, length of sequence) with the
            predicted probabilities for each element in each sequence.

        """
        if retrieve_all_probs:
            raise NotImplementedError('PredictSequenceAR does not support retrieve_all_probs')

        preds = []
        token_probs = []
        seq_prob = []
        labels = []

        if hasattr(loader.dataset.reader, 'files'):
            files = loader.dataset.reader.files
        else:
            files = loader.dataset.reader.samples[:, 0]

        for batch_idx, (image, target) in enumerate(loader, start=1):
            if batch_idx % 10 == 0 or batch_idx == 1:
                print(f'Predicting batch {batch_idx} of {len(loader)}.')

            if no_prefetcher:
                target = target.cuda()
                image = image.cuda()

            if channels_last:
                image = image.contiguous(memory_format=torch.channels_last) # pylint: disable=E1101

            with amp_autocast():
                batch_preds, batch_probs = self.decode_batch(model, image)

                preds.append(batch_preds)
                token_probs.append(batch_probs)
                seq_prob.append(np.prod(batch_probs, axis=1))

            if retrieve_labels:
                labels.append(target.cpu().numpy())

        preds = np.concatenate(preds, axis=0)
        token_probs = np.concatenate(token_probs, axis=0)
        seq_prob = np.concatenate(seq_prob, axis=0)

        if retrieve_labels:
            labels = np.concatenate(labels)

        return preds, seq_prob, files, labels, token_probs


class PredictSequenceCTC: # pylint: disable=R0903
    """ Setup for sequence prediction from CTC-trained model.

    Parameters
    ----------
    blank : int
        Value used to indicate "blank" element prediction; remove those.
    max_len : int
        Maximum length of sequences; all are padded to this length if shorter.
    pad_idx : int
        Value to use for padding.

    """
    def __init__(self, blank: int, max_len: int, pad_idx: int):
        self.blank = blank
        self.max_len = max_len
        self.pad_idx = pad_idx

    @torch.no_grad()
    def __call__( # pylint: disable=R0913, R0914
            self,
            model: torch.nn.Module,
            loader: torch.utils.data.DataLoader,
            amp_autocast: type,
            no_prefetcher: bool,
            channels_last: bool,
            retrieve_labels: bool = False,
            retrieve_all_probs: bool = False,
            ):
        """
        Obtain the predictions of a model on a dataset as well as the estimated
        probabilities of the entire sequence (assuming independence, i.e.
        estimated as the product of token probabilities). Iterates over batches
        of a data loader. Obtains predictions by "decoding" a model trained
        using CTC loss, i.e. remove the "blank" element predictions.

        Parameters
        ----------
        model : torch.nn.Module
            Neural network model.
        loader : torch.utils.data.DataLoader
            DataLoader to iterate over for batches.
        amp_autocast : type
            Type of AMP to use (can be no AMP).
        no_prefetcher : bool
            Whether loader uses prefetcher.
        channels_last : bool
            Whether to use channels last layout (C H W -> H W C).
        retrieve_labels : bool
            Whether to retrieve the labels from the DataLoader. Note that these may
            not always exist, hence the option NOT to retrieve labels. The default
            is False.
        retrieve_all_probs : bool
            Whether to retrieve probabilities/certainties of each candidate
            element at each step of the sequence.

        Returns
        -------
        preds : np.ndarray
            Array of shape (number of observations, length of sequence) with the
            predictions for each element in each sequence.
        seq_prob : np.ndarray
            Array of shape (number of observations,) with the estimated certainty
            of the specific prediction, calculated as the product of the
            certainties of the predictions of the individual elements of the
            sequence.
        files : np.ndarray
            Array of shape (number of observations,) with the filenames, including
            the full path to the file.
        labels : np.ndarray or empty list
            Array of shape (number of observations,) with labels or, provided
            `retrieve_labels` is False, an empty list.
        token_probs : np.ndarray
            Array of shape (number of observations, length of sequence) with the
            predicted probabilities for each element in each sequence.

        """
        if retrieve_all_probs:
            raise NotImplementedError('PredictSequenceCTC does not support retrieve_all_probs')

        preds = []
        token_probs = []
        seq_prob = []
        labels = []

        if hasattr(loader.dataset.reader, 'files'):
            files = loader.dataset.reader.files
        else:
            files = loader.dataset.reader.samples[:, 0]

        for batch_idx, (image, target) in enumerate(loader, start=1):
            if batch_idx % 10 == 0 or batch_idx == 1:
                print(f'Predicting on batch {batch_idx} of {len(loader)}.')

            if no_prefetcher:
                target = target.cuda()
                image = image.cuda()

            if channels_last:
                image = image.contiguous(memory_format=torch.channels_last) # pylint: disable=E1101

            with amp_autocast():
                out = model(image).detach()
                raw_pred = torch.argmax(out, dim=2).detach() # pylint: disable=E1101
                raw_prob = torch.max(torch.nn.functional.softmax(out, dim=2), dim=2)[0].detach() # pylint: disable=E1101

            for i in range(image.shape[0]):
                where_not_blank = [
                    idx for idx, p in enumerate(raw_pred[i]) if p != self.blank
                    ]
                pred = raw_pred[i, where_not_blank].cpu().numpy()
                prob = raw_prob[i, where_not_blank].cpu().numpy()

                if len(pred) < self.max_len:
                    diff = self.max_len - len(pred)
                    pred = np.concatenate([pred, [self.pad_idx] * diff])
                    prob = np.concatenate([prob, [1.0] * diff])

                preds.append(pred.reshape(1, self.max_len))
                token_probs.append(prob.reshape(1, self.max_len))
                seq_prob.append(np.prod(prob))

            if retrieve_labels:
                labels.append(target.cpu().numpy())

        preds = np.concatenate(preds, axis=0)
        token_probs = np.concatenate(token_probs, axis=0)
        seq_prob = np.array(seq_prob)

        if retrieve_labels:
            labels = np.concatenate(labels)

        return preds, seq_prob, files, labels, token_probs


def eval_sequence(
        targets: np.ndarray,
        preds: np.ndarray,
        seq_prob: np.ndarray,
        threshold: float | None = None,
        ) -> tuple[float, float | None, float | None]:
    """
    Obtain the accuracy of predictions (over the entire sequence, i.e. all
    digits must be correct for a prediction to be counted as correct). Further,
    if a threhold value is provided, the accuracy of the predictions where the
    model is "at least" as certain as the threshold value is provided, as well
    as the associated coverage (i.e. how large a share the predictions above
    the threshold constitute).

    Parameters
    ----------
    targets : np.ndarray
        Array of shape (number of observations, length of sequence) with the
        targets for each element in each sequence. Alternatively, the targets
        may be "cleaned" and in vector format, i.e. with shape
        (number of observations,), provided the same clearning has been applied
        to the predictions.
    preds : np.ndarray
        Array of shape (number of observations, length of sequence) with the
        predictions for each element in each sequence. Alternatively, the
        predictions may be "cleaned" and in vector format, i.e. with shape
        (number of observations,), provided the same clearning has been applied
        to the targets.
    seq_prob : np.ndarray
        Array of shape (number of observations,) with the estimated certainty
        of the specific prediction, calculated as the product of the
        certainties of the predictions of the individual elements of the
        sequence.
    threshold : float, optional
        The threshold value used to calculate the accuracy (and coverage) of
        predictions where the sequence probability is above the value If None,
        this is not calculated. The default is None.

    Returns
    -------
    seq_acc : float
        The sequence accuracy.
    seq_acc_threshold : float or None
        The sequence accuracy for predictions where the sequence probability
        is above the threshold. If the threshold is None, this is not
        calculated and a None value is returned.
    coverage_threshold : float or None
        The coverage of the predictions where the sequence probability
        is above the threshold. If the threshold is None, this is not
        calculated and a None value is returned.

    """
    is_equal = targets == preds

    if len(is_equal.shape) == 1:
        is_equal = is_equal.reshape(-1, 1)

    correct = np.prod(is_equal, axis=1)

    seq_acc = np.mean(correct)

    seq_acc_threshold = None
    coverage_threshold = None

    if threshold is not None:
        seq_acc_threshold = np.mean(correct[seq_prob >= threshold])
        coverage_threshold = np.mean(seq_prob >= threshold)

    return seq_acc, seq_acc_threshold, coverage_threshold


def coverage_acc_plot(
        targets: np.ndarray,
        preds: np.ndarray,
        seq_prob: np.ndarray,
        thresholds: np.ndarray,
        fn_cov_acc_plot: str | None = None,
        ):
    """
    Plot the coverage on the x-axis and the accuracy on the y-axis based on
    different thresholds (i.e. only keeping predictions with `seq_prob` above
    the threshold).

    Parameters
    ----------
    targets : np.ndarray
        Array of shape (number of observations, length of sequence) with the
        targets for each element in each sequence. Alternatively, the targets
        may be "cleaned" and in vector format, i.e. with shape
        (number of observations,), provided the same clearning has been applied
        to the predictions.
    preds : np.ndarray
        Array of shape (number of observations, length of sequence) with the
        predictions for each element in each sequence. Alternatively, the
        predictions may be "cleaned" and in vector format, i.e. with shape
        (number of observations,), provided the same clearning has been applied
        to the targets.
    seq_prob : np.ndarray
        Array of shape (number of observations,) with the estimated certainty
        of the specific prediction, calculated as the product of the
        certainties of the predictions of the individual elements of the
        sequence.
    thresholds : np.ndarray
        The threshold values, i.e. array of floats in [0, 1].
    fn_cov_acc_plot : str
        The filename used to save the plot. The default is None, in which case
        the plot is showed but not saved.

    Returns
    -------
    None.

    """
    if not has_matplotlib:
        raise ImportError('cannot create plot without matplotlib installed')

    seq_acc_list = []
    coverage_list = []
    for threshold in thresholds:
        _, seq_acc_threshold, coverage_threshold = eval_sequence(
            targets, preds, seq_prob, threshold,
            )
        seq_acc_list.append(seq_acc_threshold * 100)
        coverage_list.append(coverage_threshold * 100)

    plt.plot(coverage_list, seq_acc_list)
    plt.axhline(98, color='r', label='Human performance')
    plt.ylabel('Accuracy (%, full sequence)')
    plt.xlabel('Coverage (% - only succesfully cropped images)')
    plt.grid()
    plt.legend()

    if fn_cov_acc_plot:
        plt.savefig(fn_cov_acc_plot)
        plt.close()
    else:
        plt.show()


def certainty_acc_plot(
        targets: np.ndarray,
        preds: np.ndarray,
        seq_prob: np.ndarray,
        thresholds: np.ndarray,
        fn_cer_acc_plot: str | None = None,
        ):
    """
    Plot the sequence probability on the x-axis and the accuracy on the y-axis.

    Parameters
    ----------
    targets : np.ndarray
        Array of shape (number of observations, length of sequence) with the
        targets for each element in each sequence. Alternatively, the targets
        may be "cleaned" and in vector format, i.e. with shape
        (number of observations,), provided the same clearning has been applied
        to the predictions.
    preds : np.ndarray
        Array of shape (number of observations, length of sequence) with the
        predictions for each element in each sequence. Alternatively, the
        predictions may be "cleaned" and in vector format, i.e. with shape
        (number of observations,), provided the same clearning has been applied
        to the targets.
    seq_prob : np.ndarray
        Array of shape (number of observations,) with the estimated certainty
        of the specific prediction, calculated as the product of the
        certainties of the predictions of the individual elements of the
        sequence.
    thresholds : np.ndarray
        The threshold values, i.e. array of floats in [0, 1].
    fn_cer_acc_plot : str
        The filename used to save the plot. The default is None, in which case
        the plot is showed but not saved.

    Returns
    -------
    None.

    """
    if not has_matplotlib:
        raise ImportError('cannot create plot without matplotlib installed')

    seq_acc_list = []
    for threshold in thresholds:
        _, seq_acc_threshold, _ = eval_sequence(
            targets, preds, seq_prob, threshold,
            )
        seq_acc_list.append(seq_acc_threshold * 100)

    plt.plot(thresholds * 100, seq_acc_list)
    plt.axhline(98, color='r', label='Human performance')
    plt.ylabel('Accuracy (%, full sequence)')
    plt.xlabel('Certainty (%)')
    plt.grid()
    plt.legend()

    if fn_cer_acc_plot:
        plt.savefig(fn_cer_acc_plot)
        plt.close()
    else:
        plt.show()


def multiple_coverage_acc_plot( # pylint: disable=R0914
        eval_dfs: dict,
        fn_cov_acc_plot: str | None = None,
        lower_coverage: float = 0.5,
        horizontal_bar: tuple = (98, 'Human performance'),
        ):
    """
    Plot the coverage on the x-axis and the accuracy on the y-axis based on
    different thresholds (i.e. only keeping predictions with `seq_prob` above
    the threshold). May plot this for multiple data frames, using also subsets
    of the data, dropping e.g. easy or common classes.

    Parameters
    ----------
    eval_dfs : dict
        Dictionary of (name of data frame, data frame) entries.
    fn_cov_acc_plot : str
        The filename used to save the plot. The default is None, in which case
        the plot is showed but not saved.
    lower_coverage : float
        The lower coverage for thresholding, such as maintaining at least 50%
        of the predictions. The default is 0.5.
    horizontal_bar : tuple
        Information on horizontal bar to add to plot. If not None, in which
        case it is discarded, must be 2-tuple where first element is a number
        between 0 and 100 and the second element a string.

    Returns
    -------
    None.

    """
    if not has_matplotlib:
        raise ImportError('cannot create plot without matplotlib installed')

    if not 0 <= lower_coverage <= 1:
        raise ValueError(f'lower_coverage must be in [0, 1], got {lower_coverage}')

    assert horizontal_bar is None or (
        isinstance(horizontal_bar, tuple) and len(horizontal_bar) == 2
        and 0 <= horizontal_bar[0] <= 100 and isinstance(horizontal_bar[1], str)
        )

    for name, eval_df in eval_dfs.items():
        seq_acc_list = []
        coverage_list = []

        targets = eval_df['label'].values
        preds = eval_df['pred'].values
        seq_prob = eval_df['prob'].values
        thresholds = np.linspace(0.0, np.quantile(seq_prob, 1 - lower_coverage), 1000)

        for threshold in thresholds:
            _, seq_acc_threshold, coverage_threshold = eval_sequence(
                targets, preds, seq_prob, threshold,
                )
            seq_acc_list.append(seq_acc_threshold * 100)
            coverage_list.append(coverage_threshold * 100)

        plt.plot(coverage_list, seq_acc_list, label=name.capitalize())

    if horizontal_bar is not None:
        plt.axhline(horizontal_bar[0], color='black', label=horizontal_bar[1])

    plt.ylabel('Accuracy (%, full sequence)')
    plt.xlabel('Coverage (% of pre-thresholding images)')
    plt.grid()
    plt.legend()

    if fn_cov_acc_plot:
        plt.savefig(fn_cov_acc_plot)
        plt.close()
    else:
        plt.show()


def multiple_certainty_acc_plot(
        eval_dfs: dict,
        fn_cer_acc_plot: str | None = None,
        lower_coverage: float = 0.5,
        horizontal_bar: tuple = (98, 'Human performance'),
        ):
    """
    Plot the sequence probability on the x-axis and the accuracy on the y-axis,
    based on different thresholds (i.e. only keeping predictions with
    `seq_prob` above the threshold). May plot this for multiple data frames,
    using also subsets of the data, dropping e.g. easy or common classes.

    Parameters
    ----------
    eval_dfs : dict
        Dictionary of (name of data frame, data frame) entries.
    fn_cer_acc_plot : str
        The filename used to save the plot. The default is None, in which case
        the plot is showed but not saved.
    lower_coverage : float
        The lower coverage for thresholding, such as maintaining at least 50%
        of the predictions. The default is 0.5.
    horizontal_bar : tuple
        Information on horizontal bar to add to plot. If not None, in which
        case it is discarded, must be 2-tuple where first element is a number
        between 0 and 100 and the second element a string.

    Returns
    -------
    None.

    """
    if not has_matplotlib:
        raise ImportError('cannot create plot without matplotlib installed')

    if not 0 <= lower_coverage <= 1:
        raise ValueError(f'lower_coverage must be in [0, 1], got {lower_coverage}')

    assert horizontal_bar is None or (
        isinstance(horizontal_bar, tuple) and len(horizontal_bar) == 2
        and 0 <= horizontal_bar[0] <= 100 and isinstance(horizontal_bar[1], str)
        )

    for name, eval_df in eval_dfs.items():
        seq_acc_list = []

        targets = eval_df['label'].values
        preds = eval_df['pred'].values
        seq_prob = eval_df['prob'].values
        thresholds = np.linspace(0.0, np.quantile(seq_prob, 1 - lower_coverage), 1000)

        for threshold in thresholds:
            _, seq_acc_threshold, _ = eval_sequence(
                targets, preds, seq_prob, threshold,
                )
            seq_acc_list.append(seq_acc_threshold * 100)

        plt.plot(thresholds * 100, seq_acc_list, label=name.capitalize())

    if horizontal_bar is not None:
        plt.axhline(horizontal_bar[0], color='black', label=horizontal_bar[1])

    plt.ylabel('Accuracy (%, full sequence)')
    plt.xlabel('Certainty (%)')
    plt.grid()
    plt.legend()

    if fn_cer_acc_plot:
        plt.savefig(fn_cer_acc_plot)
        plt.close()
    else:
        plt.show()
