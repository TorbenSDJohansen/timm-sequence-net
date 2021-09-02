# -*- coding: utf-8 -*-
"""
Created on Fri Apr  9 11:19:22 2021

@author: sa-tsdj
"""


import types

from dataclasses import dataclass, field

import torch

OPTIMIZERS = {
    'sgd': torch.optim.SGD,
    'adam': torch.optim.Adam,
    }
SCHEDULERS = {
    'step_lr': torch.optim.lr_scheduler.StepLR,
    'one_cycle_lr': torch.optim.lr_scheduler.OneCycleLR,
    }


@dataclass(frozen=True) # pylint: disable=C0115
class ImageData:
    cells: list
    root_labels: str = ''
    root_images: str = ''

    @classmethod
    def constructor(cls, cells: list, root_labels: str, root_images: str) -> dict:
        """
        Performs standard train/test/predict initialization, i.e. three
        instances of ImageData, one for each. Assumes root_labels for test is
        root_labels of train with "/test" appended.

        Parameters
        ----------
        cls : ImageData
            ImageData.
        cells : list
            The list of cells used.
        root_labels : str
            The directory with the labels.
        root_images : str
            The directory with the images.

        Returns
        -------
        dict
            Dictionary with keys ("train", "test", "predict") and values each
            an instance of the class.

        """
        return {
            'train': cls(
                cells=cells, root_labels=root_labels, root_images=root_images,
                ),
            'test': cls(
                cells=cells, root_labels=''.join((root_labels, 'test/')),
                root_images=root_images,
                ),
            'predict': cls(cells=cells, root_images=root_images),
            }


@dataclass(frozen=True) # pylint: disable=C0115
class NetworkSettings:
    output_sizes: list
    feature_extractor: str = 'resnet50'
    classifier: str = 'multi-branch'
    name: str = None
    fn_pretrained: str = None
    drop_modules_pretrained: tuple = None

    def __post_init__(self):
        if self.name is None:
            object.__setattr__(
                self, 'name', '-'.join((self.feature_extractor, self.classifier))
                )


@dataclass(frozen=True) # pylint: disable=C0115
class OptimizerSettings:
    optimizer: dict = field(default_factory=lambda: {
        'optimizer_type': 'sgd',
        'lr': 0.05,
        'momentum': 0.9,
        'weight_decay': 0.0005,
        'nesterov': True,
        })
    to_freeze: list = field(default_factory=list)
    to_unfreeze: list = field(default_factory=list)


@dataclass(frozen=True) # pylint: disable=C0115
class SchedulerSettings:
    scheduler: dict = field(default_factory=lambda: {
        'scheduler_type': 'step_lr',
        'epochs_between_anneal': 30,
        'gamma': 0.1, # anneal rate, decrease lr by factor 10
        })


@dataclass(frozen=True) # pylint: disable=R0902, C0115
class DataGeneratorSettings:
    height: int
    width: int
    batch_size: int = 256
    nb_epochs: int = 100
    share_val: float = 0.05
    resize_method: str = 'resize'
    num_worker: int = 8
    nb_augments: int = 3
    magnitude: int = 6

    loss: dict = field(default_factory=lambda: {'loss_type': 'seq_loss'})


@dataclass(frozen=True) # pylint: disable=C0115
class Formatter:
    transform_label: types.FunctionType or types.MethodType
    clean_pred: types.FunctionType or types.MethodType


class ModelSettings: # pylint: disable=C0115
    def __init__( # pylint: disable=R0913
            self,
            data: dict,
            network: NetworkSettings,
            optimizer: OptimizerSettings,
            scheduler: SchedulerSettings,
            datagen: DataGeneratorSettings,
            formatter: Formatter,
        ):
        assert isinstance(data, dict)
        assert set(data.keys()) == {'train', 'test', 'predict'}

        for value in data.values():
            assert isinstance(value, ImageData) or value is None

        assert isinstance(network, NetworkSettings)
        assert isinstance(optimizer, OptimizerSettings)
        assert isinstance(scheduler, SchedulerSettings)
        assert isinstance(datagen, DataGeneratorSettings)
        assert isinstance(formatter, Formatter)

        self.data = data
        self.network = network
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.datagen = datagen
        self.formatter = formatter

    def __repr__(self):
        text = self.__class__.__name__
        text += f'\n\nTrain data: \n{self.data["train"]}\n'
        text += f'\nTest data: \n{self.data["test"]}\n'
        text += f'\nPredict data: \n{self.data["predict"]}\n'
        text += f'\nNetwork settings: \n{self.network}\n'
        text += f'\nOptimizer settings: \n{self.optimizer}\n'
        text += f'\nScheduler settings: \n{self.scheduler}\n'
        text += f'\nData generator settings: \n{self.datagen}\n'
        text += f'\nFormatter settings: \n{self.formatter}'

        return text

    @classmethod
    def constructor(cls, args: dict):
        """
        Standard constructor working on a dictionary and initializing attribute
        classes directly here rather than prior to initialization.

        Parameters
        ----------
        cls : ModelSettings
            ModelSettings.
        args : dict
            The dictionary with settings for the attribute classes.

        Returns
        -------
        cls : Instance of ModelSettings
            Instance of ModelSettings.

        """
        data = ImageData.constructor(**args['data'])

        return cls.constructor_prespecified_data(data, args)

    @classmethod
    def constructor_prespecified_data(cls, data: dict, args: dict):
        """
        Csonstructor working on a dictionary and initializing attribute
        classes directly here rather than prior to initialization, aside from
        `data`. This is useful as data more often needs to be initialized as
        a unique casesm compared to other attributes.

        Parameters
        ----------
        cls : ModelSettings
            ModelSettings.
        data : dict
            Dictionary with keys ("train", "test", "predict") and values each
            an instance of the ImageData class or None.
        args : dict
            The dictionary with settings for the attribute classes.

        Returns
        -------
        cls : Instance of ModelSettings
            Instance of ModelSettings.

        """
        if 'optimizer' not in args.keys():
            args['optimizer'] = {}

        if 'scheduler' not in args.keys():
            args['scheduler'] = {}

        assert set(x for x in args.keys() if x != 'data') == {
            'network', 'optimizer', 'scheduler', 'datagen', 'formatter',
            }

        network = NetworkSettings(**args['network'])
        optimizer = OptimizerSettings(**args['optimizer'])
        scheduler = SchedulerSettings(**args['scheduler'])
        datagen = DataGeneratorSettings(**args['datagen'])
        formatter = Formatter(**args['formatter'])

        return cls(data, network, optimizer, scheduler, datagen, formatter)

    def get_partial_data_info(self, dataset: str = 'train'): # pylint: disable=C0116
        partial_data_info = {
            'cells': self.data[dataset].cells,
            'root_labels': self.data[dataset].root_labels,
            'root_images': self.data[dataset].root_images,
            'batch_size': self.datagen.batch_size,
            'nb_epochs': self.datagen.nb_epochs,
            'share_val': self.datagen.share_val,
            'num_worker': self.datagen.num_worker,
            'transform_label': self.formatter.transform_label,
            'clean_pred': self.formatter.clean_pred,
            'loss': self.datagen.loss,
            }

        return partial_data_info

    def get_inner_model_info(self): # pylint: disable=C0116
        assert self.optimizer.optimizer['optimizer_type'] in OPTIMIZERS.keys()
        assert len(set(self.optimizer.optimizer.keys()).
                   union(set(self.scheduler.scheduler.keys())).
                   intersection({'lr', 'max_lr'})) > 0
        assert self.scheduler.scheduler['scheduler_type'] in SCHEDULERS.keys()

        inner_model_info = {
            'feature_extractor': self.network.feature_extractor,
            'classifier': self.network.classifier,
            'output_sizes': self.network.output_sizes,
            'optimizer': self.optimizer.optimizer,
            'to_freeze': self.optimizer.to_freeze,
            'to_unfreeze': self.optimizer.to_unfreeze,
            'scheduler': self.scheduler.scheduler,
            }

        if self.network.fn_pretrained is not None:
            inner_model_info['fn_pretrained'] = self.network.fn_pretrained

        if self.network.drop_modules_pretrained is not None:
            inner_model_info['drop_modules_pretrained'] = self.network.drop_modules_pretrained

        return inner_model_info


if __name__ == '__main__':
    pass
