# -*- coding: utf-8 -*-
"""
@author: sa-tsdj
"""


import os
import logging
import datetime

import torch
import cv2

import numpy as np
import pandas as pd

from timm.models import apply_test_time_pool
from timm.data import resolve_data_config, create_dataset
from timm.utils import setup_default_logging

# timmsn imports
from timmsn.utils import (
    predict_sequence,
    MontageMaker,
    )
from timmsn.models import create_model
from timmsn.data import create_loader

# other imports
from setup_custom_parsers import setup_bdatasets_parser, setup_sqnet_parser
from train import _parse_args

torch.backends.cudnn.benchmark = True
_logger = logging.getLogger('inference') # pylint: disable=C0103

def main():
    setup_default_logging()
    args, _ = _parse_args()

    args.pretrained = args.pretrained or not args.checkpoint

    if args.checkpoint == '':
        print('WARNING: Predicting without any checkpoint to load model from.')
    else:
        # If checkpoint, no sense in first loading pretrained weights and then
        # overriding with resume checkpoint.
        args.pretrained = False

    if len(args.dataset) == 1:
        args.dataset = args.dataset[0]

    parser_eval = clean_pred = None
    if isinstance(args.dataset, str) and args.dataset.startswith('bdatasets.'):
        assert args.sequence_model, 'bdatasets are for sequences'
        parser_predict, clean_pred = setup_bdatasets_parser(
            args=args, purpose='predict', split=args.bdatasets_split or 'predict',
            )
    elif args.formatter is not None:
        assert args.sequence_model
        parser_eval, clean_pred = setup_sqnet_parser(
            args=args, purpose='predict', split=args.data_split or 'predict',
            )

    if args.sequence_model:
        assert args.num_classes is not None
    else:
        assert args.num_classes is None or len(args.num_classes) == 1
        args.num_classes = None if args.num_classes is None else args.num_classes[0]

    # create model
    model = create_model(
        args.model,
        sqnet_version=args.sqnet_version,
        num_classes=args.num_classes,
        in_chans=3,
        pretrained=args.pretrained,
        checkpoint_path=args.checkpoint,
        )

    _logger.info('Model %s created, param count: %d' % # pylint: disable=W1201
                 (args.model, sum([m.numel() for m in model.parameters()])))

    config = resolve_data_config(vars(args), model=model)
    model, test_time_pool = (model, False) if args.no_test_pool else apply_test_time_pool(model, config)

    if args.num_gpu > 1:
        model = torch.nn.DataParallel(model, device_ids=list(range(args.num_gpu))).cuda()
    else:
        model = model.cuda()

    dataset = create_dataset(
        root=args.data_dir, name=parser_predict or args.dataset, split=args.val_split,
        load_bytes=args.tf_preprocessing, class_map=args.class_map)

    loader = create_loader(
        dataset,
        input_size=config['input_size'],
        batch_size=args.batch_size,
        use_prefetcher=True,
        interpolation=config['interpolation'],
        mean=config['mean'],
        std=config['std'],
        num_workers=args.workers,
        crop_pct=1.0 if test_time_pool else config['crop_pct'])

    model.eval()

    output_dir = os.path.join(
        args.output, args.experiment,
        ''.join(('pred-', datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S'))),
        )
    assert not os.path.isdir(output_dir)
    os.makedirs(output_dir)

    # TODO predict_sequence is outdated, not using things such as AMP.
    # Nice to have, as similar in structure to old way, but outdated.
    preds, seq_prob, files, _, digit_probs = predict_sequence(model, loader, False)

    print('Cleaning predictions and labels.')
    preds_clean = np.array(list(map(clean_pred, preds)))

    pred_df = pd.DataFrame({
        'filename_full': files,
        'pred': preds_clean,
        'prob': seq_prob,
        })

    if args.return_individual_probs:
        for i, probs in enumerate(digit_probs.T):
            pred_df[f'prob_{i}'] = probs

    print(f'Writing output to "{output_dir}".')

    montage_maker = MontageMaker(
        files=files,
        im_shape=tuple(args.input_size[-2:][::-1]),
        preds=preds_clean,
        seq_prob=seq_prob,
        targets=None,
        )
    montage = montage_maker.build_simple_montage((2, 10))
    cv2.imwrite(os.path.join(output_dir, 'montage.png'), montage) # pylint: disable=E1101

    pred_df.to_csv(os.path.join(output_dir, 'preds.csv'), index=False)


if __name__ == '__main__':
    main()
