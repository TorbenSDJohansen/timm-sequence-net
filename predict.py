# -*- coding: utf-8 -*-
"""
Created on Fri Oct 29 10:20:45 2021

@author: sa-tsdj
"""


import os
import time
import logging
import datetime

import torch
import cv2

import numpy as np
import pandas as pd

from timm.models import apply_test_time_pool
from timm.data import resolve_data_config, create_dataset
from timm.utils import AverageMeter, setup_default_logging

# timmsn imports
from timmsn.utils import (
    predict_sequence,
    MontageMaker,
    )
from timmsn.models import custom_create_model
from timmsn.data import custom_create_loader

# other imports
from setup_custom_parsers import setup_bdatasets_parser
from main import _parse_args

torch.backends.cudnn.benchmark = True
_logger = logging.getLogger('inference')

def main():
    setup_default_logging()
    args, _ = _parse_args()

    args.pretrained = args.pretrained or not args.checkpoint

    if args.checkpoint == '':
        print('WARNING: Predicting without any checkpoint to load model from.')

    parser_predict = None
    if args.dataset.startswith('bdatasets.'):
        assert args.sequence_model, 'bdatasets are for sequences'
        parser_predict, clean_pred = setup_bdatasets_parser(
            args=args, purpose='predict', split=args.bdatasets_split or 'predict',
            )

    if args.sequence_model:
        assert args.num_classes is not None
    else:
        assert args.num_classes is None or len(args.num_classes) == 1
        args.num_classes = None if args.num_classes is None else args.num_classes[0]

    # create model
    model = custom_create_model(
        args.model,
        num_classes=args.num_classes,
        in_chans=3,
        pretrained=args.pretrained,
        checkpoint_path=args.checkpoint,
        )

    _logger.info('Model %s created, param count: %d' %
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

    loader = custom_create_loader(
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

    #################

    output_dir = os.path.join(
        args.output, args.experiment,
        ''.join(('eval-', datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S'))),
        )
    assert not os.path.isdir(output_dir)
    os.makedirs(output_dir)

    # TODO predict_sequence is outdated, not using things such as AMP.
    # Nice to have, as similar in structure to old way, but outdated.
    preds, seq_prob, files, labels, digit_probs = predict_sequence(model, loader, False)

    print('Cleaning predictions and labels.')
    preds_clean = np.array(list(map(clean_pred, preds)))
    labels_clean = np.array(list(map(clean_pred, labels.astype(int))))

    pred_df = pd.DataFrame({
        'filename_full': files,
        'label': labels_clean,
        'pred': preds_clean,
        'prob': seq_prob,
        })

    if args.return_individual_probs:
        for i, probs in enumerate(digit_probs.T):
            pred_df[f'prob_{i}'] = probs

    eval_dfs = {'full': pred_df,}
    if args.eval_plots_omit_most_occ > 0:
        vals, counts = np.unique(labels_clean, return_counts=True)
        sort_occ = pd.DataFrame({'vals': vals, 'counts': counts}).sort_values(
            'counts', ascending=False,
            )['vals'].values
        eval_dfs = {
            **eval_dfs,
            **{f'excluding {tuple(sort_occ[0:i])}': pred_df[~pred_df['label'].isin(sort_occ[:i])]
               for i in range(1, 1 + args.eval_plots_omit_most_occ)}
            }
        eval_dfs = {k: v for k, v in eval_dfs.items() if len(v) > 0}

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

    #################

    k = min(args.topk, args.num_classes)
    batch_time = AverageMeter()
    end = time.time()
    topk_ids = []
    with torch.no_grad():
        for batch_idx, (input, _) in enumerate(loader):
            input = input.cuda()
            labels = model(input)
            topk = labels.topk(k)[1]
            topk_ids.append(topk.cpu().numpy())

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if batch_idx % args.log_freq == 0:
                _logger.info('Predict: [{0}/{1}] Time {batch_time.val:.3f} ({batch_time.avg:.3f})'.format(
                    batch_idx, len(loader), batch_time=batch_time))

    topk_ids = np.concatenate(topk_ids, axis=0)

    with open(os.path.join(args.output_dir, './topk_ids.csv'), 'w') as out_file:
        filenames = loader.dataset.filenames(basename=True)
        for filename, label in zip(filenames, topk_ids):
            out_file.write('{0},{1}\n'.format(
                filename, ','.join([str(v) for v in label])))


if __name__ == '__main__':
    main()
