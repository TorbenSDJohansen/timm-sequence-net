# -*- coding: utf-8 -*-
"""
Created on Sun Sep 26 13:41:35 2021

@author: sa-tsdj
"""

import os
import csv
import glob
import time
import logging
from collections import OrderedDict
from contextlib import suppress

from cv2 import cv2

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.parallel

from timm.models import apply_test_time_pool, load_checkpoint, is_model, list_models
from timm.data import create_dataset, create_loader, resolve_data_config, RealLabelsImagenet
from timm.utils import accuracy, AverageMeter, natural_key, setup_default_logging, set_jit_legacy

# timmsn imports
from timmsn.loss import SequenceCrossEntropy
from timmsn.data.parsers import ParserSequenceNet
from timmsn.utils import (
    prepare_labels,
    sequence_accuracy,
    predict_sequence,
    multiple_coverage_acc_plot,
    multiple_certainty_acc_plot,
    MontageMaker
    )
from timmsn.models import custom_create_model

# data imports
try:
    import bdatasets
except ImportError:
    bdatasets = None

# other imports
from argparser import construct_parser

has_apex = False # pylint: disable=C0103
try:
    from apex import amp
    has_apex = True # pylint: disable=C0103
except ImportError:
    pass

has_native_amp = False # pylint: disable=C0103
try:
    if getattr(torch.cuda.amp, 'autocast') is not None:
        has_native_amp = True # pylint: disable=C0103
except AttributeError:
    pass

torch.backends.cudnn.benchmark = True
_logger = logging.getLogger('validate') # pylint: disable=C0103

def _setup_bdatasets_parser(args):
    dataset = args.dataset[10:]
    dataset in bdatasets.list_datasets(), 'requested non-existen dataset {dataset}. Available: {bdatasets.list_datasets()}'

    print(f'Setting up `bdataset` dataset {dataset}!')

    data_info_test = bdatasets.create_dataset(dataset, 'test')

    if args.num_classes is None:
        args.num_classes = data_info_test['num_classes']
        print(f'`--num-classes` not specified. Using dataset default: {args.num_classes}')

    labels_raw_test = prepare_labels(
        cells=data_info_test['cells'],
        root_labels=data_info_test['root_labels'],
        root_images=data_info_test['root_images'],
        )

    parser_eval = ParserSequenceNet(
        labels_raw=labels_raw_test,
        transform_to_label=data_info_test['transform_label'],
        )

    return parser_eval, data_info_test['clean_pred']


def validate(args): # pylint: disable=C0116, R0914, R0912, R0915
    # might as well try to validate something
    args.pretrained = args.pretrained or not args.checkpoint

    parser_eval = None
    if args.dataset[:10] == 'bdatasets.':
        assert args.sequence_model
        assert bdatasets is not None, '`bdatasets` not installed!'
        parser_eval, clean_pred = _setup_bdatasets_parser(args)

    if args.sequence_model:
        assert args.num_classes is not None
    else:
        assert args.num_classes is None or len(args.num_classes) == 1
        args.num_classes = None if args.num_classes is None else args.num_classes[0]

    args.prefetcher = not args.no_prefetcher
    amp_autocast = suppress  # do nothing
    if args.amp:
        if has_native_amp:
            args.native_amp = True
        elif has_apex:
            args.apex_amp = True
        else:
            _logger.warning("Neither APEX or Native Torch AMP is available.")
    assert not args.apex_amp or not args.native_amp, "Only one AMP mode should be set."
    if args.native_amp:
        amp_autocast = torch.cuda.amp.autocast
        _logger.info('Validating in mixed precision with native PyTorch AMP.')
    elif args.apex_amp:
        _logger.info('Validating in mixed precision with NVIDIA APEX AMP.')
    else:
        _logger.info('Validating in float32. AMP not enabled.')

    if args.legacy_jit:
        set_jit_legacy()

    # create model
    model = custom_create_model(
        args.model,
        pretrained=args.pretrained,
        num_classes=args.num_classes,
        in_chans=3,
        global_pool=args.gp,
        scriptable=args.torchscript)
    if args.num_classes is None:
        assert hasattr(model, 'num_classes'), 'Model must have `num_classes` attr if not set on cmd line/config.'
        args.num_classes = model.num_classes

    if args.checkpoint: # FIXME if no checkpoint, load last from folder?
        load_checkpoint(model, args.checkpoint, args.use_ema)

    param_count = sum([m.numel() for m in model.parameters()])
    _logger.info('Model %s created, param count: %d' % (args.model, param_count))

    data_config = resolve_data_config(vars(args), model=model, use_test_size=True, verbose=True)
    test_time_pool = False
    if not args.no_test_pool:
        model, test_time_pool = apply_test_time_pool(model, data_config, use_test_size=True)

    if args.torchscript:
        torch.jit.optimized_execution(True)
        model = torch.jit.script(model)

    model = model.cuda()
    if args.apex_amp:
        model = amp.initialize(model, opt_level='O1')

    if args.channels_last:
        model = model.to(memory_format=torch.channels_last) # pylint: disable=E1101

    if args.num_gpu > 1:
        model = torch.nn.DataParallel(model, device_ids=list(range(args.num_gpu)))

    if args.sequence_model:
        criterion = SequenceCrossEntropy().cuda()
    else:
        criterion = nn.CrossEntropyLoss().cuda()

    # setup accuracy function
    if args.sequence_model:
        validate_accuracy_fn = sequence_accuracy
    else:
        validate_accuracy_fn = accuracy

    dataset = create_dataset(
        root=args.data_dir, name=parser_eval or args.dataset, split=args.val_split,
        load_bytes=args.tf_preprocessing, class_map=args.class_map)

    if args.valid_labels:
        with open(args.valid_labels, 'r') as f: # pylint: disable=C0103
            valid_labels = {int(line.rstrip()) for line in f}
            valid_labels = [i in valid_labels for i in range(args.num_classes)]
    else:
        valid_labels = None

    if args.real_labels:
        real_labels = RealLabelsImagenet(dataset.filenames(basename=True), real_json=args.real_labels)
    else:
        real_labels = None

    crop_pct = 1.0 if test_time_pool else data_config['crop_pct']
    loader = create_loader(
        dataset,
        input_size=data_config['input_size'],
        batch_size=args.batch_size,
        use_prefetcher=args.prefetcher,
        interpolation=data_config['interpolation'],
        mean=data_config['mean'],
        std=data_config['std'],
        num_workers=args.workers,
        crop_pct=crop_pct,
        pin_memory=args.pin_mem,
        tf_preprocessing=args.tf_preprocessing)

    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    model.eval()

    preds, seq_prob, files, labels, digit_probs = predict_sequence(model, loader, True)

    print('Cleaning predictions and labels.')
    preds_clean = np.array(list(map(clean_pred, preds)))
    labels_clean = np.array(list(map(clean_pred, labels.astype(int))))
    
    pred_df = pd.DataFrame({
        'filename_full': files,
        'label': labels_clean,
        'pred': preds_clean,
        'prob': seq_prob,
        })
    
    if False: # FIXME make part of args.
        for i, probs in enumerate(digit_probs.T):
            pred_df[f'prob_{i}'] = probs

    # Identify most occuring labels - interesting to also look at performance
    # when discarding those, as some cases are easy due to highly imbalanced
    # classes, i.e. one or a few classes making up a large share of all the
    # labels.
    vals, counts = np.unique(labels_clean, return_counts=True)
    sort_occ = pd.DataFrame({'vals': vals, 'counts': counts}).sort_values(
        'counts', ascending=False,
        )['vals'].values

    eval_dfs = {
        'full': pred_df,
        f'excluding {tuple(sort_occ[0:1])}': pred_df[~pred_df['label'].isin(sort_occ[:1])],
        f'excluding {tuple(sort_occ[0:2])}': pred_df[~pred_df['label'].isin(sort_occ[:2])],
        f'excluding {tuple(sort_occ[0:3])}': pred_df[~pred_df['label'].isin(sort_occ[:3])],
        }
    eval_dfs = {k: v for k, v in eval_dfs.items() if len(v) > 0}

    multiple_coverage_acc_plot(
        eval_dfs=eval_dfs,
        fn_cov_acc_plot='test1.png', # FIXME
        )
    multiple_certainty_acc_plot(
        eval_dfs=eval_dfs,
        fn_cer_acc_plot='test2.png'
        )

    im_shape = tuple(args.input_size[-2:][::-1])

    montage_maker = MontageMaker(
        files,
        preds_clean,
        seq_prob,
        im_shape,
        labels_clean,
        )
    montage = montage_maker.build_correct_incorrect_montage(10)
    cv2.imwrite('test3.png', montage)

    pred_df.to_csv('test4.csv', index=False)

    # return

    with torch.no_grad():
        # warmup, reduce variability of first batch time, especially for comparing torchscript vs non
        input = torch.randn((args.batch_size,) + tuple(data_config['input_size'])).cuda() # pylint: disable=E1101
        if args.channels_last:
            input = input.contiguous(memory_format=torch.channels_last) # pylint: disable=E1101
        model(input)
        end = time.time()
        for batch_idx, (input, target) in enumerate(loader):
            if args.no_prefetcher:
                target = target.cuda()
                input = input.cuda()
            if args.channels_last:
                input = input.contiguous(memory_format=torch.channels_last) # pylint: disable=E1101

            # compute output
            with amp_autocast():
                output = model(input)

            if valid_labels is not None:
                output = output[:, valid_labels]
            loss = criterion(output, target)

            if real_labels is not None:
                real_labels.add_result(output)

            # measure accuracy and record loss
            # acc1, acc5 = validate_accuracy_fn(output.detach(), target, topk=(1, 5))
            acc1, acc5 = validate_accuracy_fn(output, target, topk=(1, 5))
            losses.update(loss.item(), input.size(0))
            # top1.update(acc1.item(), input.size(0))
            # top5.update(acc5.item(), input.size(0))
            top1.update(acc1.item(), target.size(0))
            top5.update(acc5.item(), target.size(0))

            # measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            if batch_idx % args.log_interval == 0:
                _logger.info(
                    'Test: [{0:>4d}/{1}]  '
                    'Time: {batch_time.val:.3f}s ({batch_time.avg:.3f}s, {rate_avg:>7.2f}/s)  '
                    'Loss: {loss.val:>7.4f} ({loss.avg:>6.4f})  '
                    'Acc@1: {top1.val:>7.3f} ({top1.avg:>7.3f})  '
                    'Acc@5: {top5.val:>7.3f} ({top5.avg:>7.3f})'.format(
                        batch_idx, len(loader), batch_time=batch_time,
                        rate_avg=input.size(0) / batch_time.avg,
                        loss=losses, top1=top1, top5=top5))

    if real_labels is not None:
        # real labels mode replaces topk values at the end
        top1a, top5a = real_labels.get_accuracy(k=1), real_labels.get_accuracy(k=5)
    else:
        top1a, top5a = top1.avg, top5.avg
    results = OrderedDict(
        top1=round(top1a, 4), top1_err=round(100 - top1a, 4),
        top5=round(top5a, 4), top5_err=round(100 - top5a, 4),
        param_count=round(param_count / 1e6, 2),
        img_size=data_config['input_size'][-1],
        cropt_pct=crop_pct,
        interpolation=data_config['interpolation'])

    _logger.info(' * Acc@1 {:.3f} ({:.3f}) Acc@5 {:.3f} ({:.3f})'.format(
        results['top1'], results['top1_err'], results['top5'], results['top5_err']))

    return results


def main(): # pylint: disable=C0116
    setup_default_logging()
    _, parser = construct_parser()
    args = parser.parse_args()
    model_cfgs = []
    model_names = []
    if os.path.isdir(args.checkpoint):
        # validate all checkpoints in a path with same model
        checkpoints = glob.glob(args.checkpoint + '/*.pth.tar')
        checkpoints += glob.glob(args.checkpoint + '/*.pth')
        model_names = list_models(args.model)
        model_cfgs = [(args.model, c) for c in sorted(checkpoints, key=natural_key)]
    else:
        if args.model == 'all':
            # validate all models in a list of names with pretrained checkpoints
            args.pretrained = True
            model_names = list_models(pretrained=True, exclude_filters=['*_in21k', '*_in22k'])
            model_cfgs = [(n, '') for n in model_names]
        elif not is_model(args.model):
            # model name doesn't exist, try as wildcard filter
            model_names = list_models(args.model)
            model_cfgs = [(n, '') for n in model_names]

    if len(model_cfgs):
        results_file = args.results_file or './results-all.csv'
        _logger.info('Running bulk validation on these pretrained models: {}'.format(', '.join(model_names)))
        results = []
        try:
            start_batch_size = args.batch_size
            for m, c in model_cfgs: # pylint: disable=C0103
                batch_size = start_batch_size
                args.model = m
                args.checkpoint = c
                result = OrderedDict(model=args.model)
                r = {} # pylint: disable=C0103
                while not r and batch_size >= args.num_gpu:
                    torch.cuda.empty_cache()
                    try:
                        args.batch_size = batch_size
                        print('Validating with batch size: %d' % args.batch_size)
                        r = validate(args) # pylint: disable=C0103
                    except RuntimeError as e: # pylint: disable=C0103
                        if batch_size <= args.num_gpu:
                            print("Validation failed with no ability to reduce batch size. Exiting.")
                            raise e
                        batch_size = max(batch_size // 2, args.num_gpu)
                        print("Validation failed, reducing batch size by 50%")
                result.update(r)
                if args.checkpoint:
                    result['checkpoint'] = args.checkpoint
                results.append(result)
        except KeyboardInterrupt:
            pass
        results = sorted(results, key=lambda x: x['top1'], reverse=True)
        if len(results):
            write_results(results_file, results)
    else:
        validate(args)


def write_results(results_file, results): # pylint: disable=C0116
    with open(results_file, mode='w') as cf: # pylint: disable=C0103
        dw = csv.DictWriter(cf, fieldnames=results[0].keys()) # pylint: disable=C0103
        dw.writeheader()
        for r in results: # pylint: disable=C0103
            dw.writerow(r)
        cf.flush()


if __name__ == '__main__':
    main()
