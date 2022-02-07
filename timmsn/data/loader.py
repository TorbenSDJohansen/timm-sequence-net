# -*- coding: utf-8 -*-
"""
Created on Mon Oct 11 11:21:34 2021

@author: sa-tsdj
"""


import torch.utils.data

from timm.data.transforms_factory import create_transform
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from timm.data.distributed_sampler import OrderedDistributedSampler
from timm.data.loader import (
    fast_collate, PrefetchLoader, MultiEpochsDataLoader,
    )
from timm.data.loader import create_loader as timm_create_loader

from .transforms import Resize, ResizePad




def _get_resize_pad(
        input_size: tuple or list, settings: str, interpolation: str,
        ):
    placement_x, placement_y, padding_mode = settings.split('-')

    assert placement_x in ResizePad.PLACEMENTS_X, settings
    assert placement_y in ResizePad.PLACEMENTS_Y, settings
    assert padding_mode in ResizePad.PADDING_MODES, settings

    return ResizePad(
        target_h=input_size[1],
        target_w=input_size[2],
        placement=(placement_x, placement_y),
        padding_mode=padding_mode,
        interpolation=interpolation,
        )


def _get_new_resize_method(
        input_size: tuple or list, resize_method: str, interpolation: str,
        ):
    _split = resize_method.split('-')
    method = _split[0].lower()
    settings = '-'.join(_split[1:]).lower()

    assert method in ('resizepad', 'resize')

    if method == 'resizepad':
        return _get_resize_pad(input_size, settings, interpolation=interpolation)
    if method == 'resize':
        return Resize(
            target_h=input_size[1],
            target_w=input_size[2],
            interpolation=interpolation,
            )

    raise Exception


def create_loader(
        args,
        dataset,
        input_size,
        batch_size,
        resize_method=None,
        is_training=False,
        use_prefetcher=True,
        no_aug=False,
        re_prob=0.,
        re_mode='const',
        re_count=1,
        re_split=False,
        scale=None,
        ratio=None,
        hflip=0.5,
        vflip=0.,
        color_jitter=0.4,
        auto_augment=None,
        num_aug_splits=0,
        interpolation='bilinear',
        mean=IMAGENET_DEFAULT_MEAN,
        std=IMAGENET_DEFAULT_STD,
        num_workers=1,
        distributed=False,
        crop_pct=None,
        collate_fn=None,
        pin_memory=False,
        fp16=False,
        tf_preprocessing=False,
        use_multi_epochs_loader=False,
        persistent_workers=True,
):
    if not resize_method:
        return timm_create_loader(
            dataset,
            input_size,
            batch_size,
            is_training=is_training,
            use_prefetcher=use_prefetcher,
            no_aug=no_aug,
            re_prob=re_prob,
            re_mode=re_mode,
            re_count=re_count,
            re_split=re_split,
            scale=scale,
            ratio=ratio,
            hflip=hflip,
            vflip=vflip,
            color_jitter=color_jitter,
            auto_augment=auto_augment,
            num_aug_splits=num_aug_splits,
            interpolation=interpolation,
            mean=mean,
            std=std,
            num_workers=num_workers,
            distributed=distributed,
            crop_pct=crop_pct,
            collate_fn=collate_fn,
            pin_memory=pin_memory,
            fp16=fp16,
            tf_preprocessing=tf_preprocessing,
            use_multi_epochs_loader=use_multi_epochs_loader,
            persistent_workers=persistent_workers,
            )

    re_num_splits = 0
    if re_split:
        # apply RE to second half of batch if no aug split otherwise line up with aug split
        re_num_splits = num_aug_splits or 2
    dataset.transform = create_transform(
        input_size,
        is_training=is_training,
        use_prefetcher=use_prefetcher,
        no_aug=no_aug,
        scale=scale,
        ratio=ratio,
        hflip=hflip,
        vflip=vflip,
        color_jitter=color_jitter,
        auto_augment=auto_augment,
        interpolation=interpolation,
        mean=mean,
        std=std,
        crop_pct=crop_pct,
        tf_preprocessing=tf_preprocessing,
        re_prob=re_prob,
        re_mode=re_mode,
        re_count=re_count,
        re_num_splits=re_num_splits,
        separate=num_aug_splits > 0,
    )

    # Below adjusts to ResizePad.
    pstr = 'Using custom resize method instead of RandomResizedCropAndInterpolation '
    pstr += f'as first transform with settings "{resize_method}". '
    pstr += 'This implies arguments ratio and scale are not used.'
    if args.local_rank == 0:
        print(pstr)

    nb_drop = 1 if is_training and not no_aug else 2
    del dataset.transform.transforms[:nb_drop]
    dataset.transform.transforms.insert(
        0, _get_new_resize_method(input_size, resize_method, interpolation),
        )

    sampler = None
    if distributed and not isinstance(dataset, torch.utils.data.IterableDataset):
        if is_training:
            sampler = torch.utils.data.distributed.DistributedSampler(dataset)
        else:
            # This will add extra duplicate entries to result in equal num
            # of samples per-process, will slightly alter validation results
            sampler = OrderedDistributedSampler(dataset)

    if collate_fn is None:
        collate_fn = fast_collate if use_prefetcher else torch.utils.data.dataloader.default_collate

    loader_class = torch.utils.data.DataLoader

    if use_multi_epochs_loader:
        loader_class = MultiEpochsDataLoader

    loader_args = dict(
        batch_size=batch_size,
        shuffle=not isinstance(dataset, torch.utils.data.IterableDataset) and sampler is None and is_training,
        num_workers=num_workers,
        sampler=sampler,
        collate_fn=collate_fn,
        pin_memory=pin_memory,
        drop_last=is_training,
        persistent_workers=persistent_workers)
    try:
        loader = loader_class(dataset, **loader_args)
    except TypeError as e:
        loader_args.pop('persistent_workers')  # only in Pytorch 1.7+
        loader = loader_class(dataset, **loader_args)
    if use_prefetcher:
        prefetch_re_prob = re_prob if is_training and not no_aug else 0.
        loader = PrefetchLoader(
            loader,
            mean=mean,
            std=std,
            fp16=fp16,
            re_prob=prefetch_re_prob,
            re_mode=re_mode,
            re_count=re_count,
            re_num_splits=re_num_splits
        )

    return loader
