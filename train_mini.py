"""
@author: tsdj

"""

import argparse
import logging
import math
import os
import warnings

from contextlib import suppress
from datetime import datetime

import torch

from torch.nn.parallel import DistributedDataParallel as NativeDDP

# timm imports
from timm.data import (
    create_dataset,
    resolve_data_config,
    )
from timm.layers import convert_splitbn_model

from timm.models import (
    safe_model_name,
    resume_checkpoint,
    )
from timm.utils import (
    NativeScaler,
    distribute_bn,
    setup_default_logging,
    random_seed,
    get_outdir,
    )
from timm.optim import create_optimizer_v2, optimizer_kwargs
from timm.scheduler import create_scheduler

# timmsn imports
from timmsn.loss import (
    SequenceCrossEntropy,
    LabelSmoothingSequenceCrossEntropy, # TODO consider using v2
    Seq2SeqCrossEntropy,
    LabelSmoothingSeq2SeqCrossEntropy,
    )
from timmsn.utils import (
    sequence_accuracy,
    Seq2SeqAccuracy,
    initial_log,
    wandb_init,
    CheckpointSaver,
    )
from timmsn.models import create_model_v2
from timmsn.data import (
    create_loader,
    create_synth_dataset,
    )
from timmsn.data.parsers import (
    setup_sqnet_parser,
    setup_tarball_parser,
    setup_synthetic_parser,
    setup_sqnet_parser_from_db,
    SynthParser,
    )
from timmsn.data.formatters.constants import PAD_IDX

# other imports
from argparser import parse_args
from engine import train_one_epoch_minimal

has_amp = False # pylint: disable=C0103
try:
    if getattr(torch.cuda.amp, 'autocast') is not None:
        has_amp = True # pylint: disable=C0103
except AttributeError:
    pass

has_wandb = True # pylint: disable=C0103
try:
    # want to do import to set has_wandb even if not used directly
    import wandb # pylint: disable=W0611
except ImportError:
    has_wandb = False # pylint: disable=C0103


warnings.filterwarnings('always', category=DeprecationWarning, module='timmsn')
torch.backends.cudnn.benchmark = True
_logger = logging.getLogger('train') # pylint: disable=C0103


def dispath_setup_fn(args: argparse.Namespace):
    if args.dataset_structure == 'prepared':
        fn_labels_train = os.path.join(args.data_dir, 'train_labels.db')

        fn_labels_eval = os.path.join(args.data_dir, 'eval_labels.db')
        fn_labels_eval = fn_labels_eval if os.path.isfile(fn_labels_eval) else None

        parser_train, parser_eval, clean_pred, num_classes = setup_sqnet_parser_from_db(
            formatter_name=args.formatter,
            fn_labels_train=fn_labels_train,
            fn_labels_eval=fn_labels_eval,
            num_classes=args.num_classes,
            verbose=args.local_rank,
            formatter_kwargs=args.formatter_kwargs,
        )

        return parser_train, parser_eval, clean_pred, num_classes

    if isinstance(args.dataset, str) and args.dataset.startswith('synthetic'):
        setup_fn = setup_synthetic_parser
    elif args.read_from_tar:
        setup_fn = setup_tarball_parser
    else:
        setup_fn = setup_sqnet_parser

    parser_train, parser_eval, clean_pred, num_classes = setup_fn(
        purpose='train',
        dataset=args.dataset,
        data_dir=args.data_dir,
        dataset_structure=args.dataset_structure,
        evalset=args.evalset,
        formatter_name=args.formatter,
        num_classes=args.num_classes,
        split=args.data_split,
        verbose=args.local_rank,
        formatter_kwargs=args.formatter_kwargs,
        dataset_cells=args.dataset_cells,
        dataset_cells_eval=args.dataset_cells_eval,
        labels_subdir=args.labels_subdir,
    )

    return parser_train, parser_eval, clean_pred, num_classes


def main(): # pylint: disable=R0914, R0912, R0915, C0116
    setup_default_logging()
    args, args_text = parse_args()

    if len(args.dataset) == 1:
        args.dataset = args.dataset[0]

    if args.formatter is None:
        raise ValueError('Must provide value for option --formatter.')

    parser_train, parser_eval, clean_pred, num_classes = dispath_setup_fn(args)

    args.num_classes = num_classes
    assert args.num_classes is not None

    args.prefetcher = not args.no_prefetcher
    args.distributed = False

    if 'WORLD_SIZE' in os.environ:
        args.distributed = int(os.environ['WORLD_SIZE']) > 1

    args.device = 'cuda:0'
    args.world_size = 1
    args.rank = 0 # global rank
    if args.distributed:
        args.device = 'cuda:%d' % args.local_rank
        torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group(backend='gloo', init_method='env://')
        args.world_size = torch.distributed.get_world_size()
        args.rank = torch.distributed.get_rank()
        _logger.info('Training in distributed mode with multiple processes, 1 GPU per process. Process %d, total %d.' # pylint: disable=W1201
                     % (args.rank, args.world_size))
    else:
        _logger.info('Training with a single process on 1 GPUs.')
    assert args.rank >= 0

    random_seed(args.seed, args.rank)

    # See if implicit --resume is possible.
    if args.resume == '' and args.output != '' and args.experiment != '':
        potential_resume = os.path.join(args.output, args.experiment, 'last.pth.tar')
        if os.path.isfile(potential_resume):
            args.resume = potential_resume
            if args.local_rank == 0:
                print(f'--resume not specified, but continuing from experiment where checkpoint exists. Using "{args.resume}" to resume from.')

    # If resuming, no sense in first loading pretrained weights or initial
    # checkpoint and then overwriting with resume checkpoint.
    if args.resume:
        args.pretrained = False
        args.initial_checkpoint = ''
    elif args.initial_checkpoint: # And no sense 2x load here either
        args.pretrained = False

    model: torch.nn.Module = create_model_v2(
        args.model,
        sqnet_version=args.sqnet_version,
        pretrained=args.pretrained,
        num_classes=args.num_classes,
        drop_rate=args.drop,
        drop_path_rate=args.drop_path,
        drop_block_rate=args.drop_block,
        global_pool=args.gp,
        bn_momentum=args.bn_momentum,
        bn_eps=args.bn_eps,
        scriptable=args.torchscript,
        checkpoint_path=args.initial_checkpoint,
        drop_modules=args.drop_modules,
        image_size=args.input_size,
        classifier_name=args.classifier,
        tl_from_input_size=args.tl_from_input_size,
        )

    if args.num_classes is None:
        assert hasattr(model, 'num_classes'), 'Model must have `num_classes` attr if not set on cmd line/config.'
        args.num_classes = model.num_classes

    if args.local_rank == 0:
        _logger.info('Model {} created with classifier {}, param count: {}'.format( # pylint: disable=W1202
            safe_model_name(args.model),
            args.classifier,
            sum(m.numel() for m in model.parameters())),
            )

    data_config = resolve_data_config(vars(args), model=model, verbose=args.local_rank == 0)

    # setup augmentation batch splits for contrastive loss or split bn
    num_aug_splits = 0
    if args.aug_splits > 0:
        assert args.aug_splits > 1, 'A split of 1 makes no sense'
        num_aug_splits = args.aug_splits

    # enable split bn (separate bn stats per batch-portion)
    if args.split_bn:
        assert num_aug_splits > 1 or args.resplit
        model: torch.nn.Module = convert_splitbn_model(model, max(num_aug_splits, 2))

    # move model to GPU, enable channels last layout if set
    model.cuda()
    if args.channels_last:
        model = model.to(memory_format=torch.channels_last) # pylint: disable=E1101

    # setup synchronized BatchNorm for distributed training
    if args.distributed and args.sync_bn:
        assert not args.split_bn
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        if args.local_rank == 0:
            _logger.info(
                'Converted model to use Synchronized BatchNorm. WARNING: You may have issues if using '
                'zero initialized BN layers (enabled by default for ResNets) while sync-bn enabled.')

    if args.torchscript:
        assert not args.sync_bn, 'Cannot use SyncBatchNorm with torchscripted model'
        model = torch.jit.script(model)

    optimizer = create_optimizer_v2(model, **optimizer_kwargs(cfg=args))

    # setup automatic mixed-precision (AMP) loss scaling and op casting
    amp_autocast = suppress # do nothing
    loss_scaler = None
    if args.amp and has_amp:
        amp_autocast = torch.cuda.amp.autocast
        loss_scaler = NativeScaler()
        if args.local_rank == 0:
            _logger.info('Using native Torch AMP. Training in mixed precision.')
    elif args.amp:
        if args.local_rank == 0:
            _logger.warning("AMP is not available, using float32. Upgrade to PyTorch>=1.6")
    else:
        if args.local_rank == 0:
            _logger.info('AMP not enabled. Training in float32.')

    total_steps: int = args.epochs * math.ceil(len(parser_train) / args.batch_size) # TODO ensure this works when multiple GPUs present
    current_step: int = 0

    # optionally resume from a checkpoint
    if args.resume:
        current_step = resume_checkpoint(
            model, args.resume,
            optimizer=None if args.no_resume_opt else optimizer,
            loss_scaler=None if args.no_resume_opt else loss_scaler,
            log_info=args.local_rank == 0,
        )

    # setup distributed training
    if args.distributed:
        if args.local_rank == 0:
            _logger.info("Using native Torch DistributedDataParallel.")
        model = NativeDDP(model, device_ids=[args.local_rank])  # can use device str in Torch >= 1.1

    # setup learning rate schedule and starting epoch
    args.sched_on_updates = True
    lr_scheduler, _ = create_scheduler(
        args,
        optimizer,
        updates_per_epoch=math.ceil(len(parser_train) // args.batch_size),
    )

    if lr_scheduler is not None:
        lr_scheduler.step_update(num_updates=current_step)

    if args.local_rank == 0:
        _logger.info('Scheduled steps: {} ({}-{})'.format(total_steps - current_step, current_step, total_steps - 1)) # pylint: disable=W1202

    # create the train and eval datasets
    if isinstance(parser_train, SynthParser):
        dataset_train = create_synth_dataset(parser_train, args.dataset)
        dataset_eval = create_synth_dataset(parser_eval, args.dataset)
    else:
        dataset_train = create_dataset(
            parser_train or args.dataset,
            root=args.data_dir, split=args.train_split, is_training=True,
            batch_size=args.batch_size, repeats=args.epoch_repeats)
        dataset_eval = create_dataset(
            parser_eval or args.dataset,
            root=args.data_dir, split=args.val_split, is_training=False,
            batch_size=args.batch_size)

    # create data loaders w/ augmentation pipeiine
    train_interpolation = args.train_interpolation

    if args.no_aug or not train_interpolation:
        train_interpolation = data_config['interpolation']

    loader_train = create_loader(
        dataset_train,
        input_size=data_config['input_size'],
        batch_size=args.batch_size,
        resize_method=args.resize_method,
        is_training=True,
        use_prefetcher=args.prefetcher,
        no_aug=args.no_aug,
        re_prob=args.reprob,
        re_mode=args.remode,
        re_count=args.recount,
        re_split=args.resplit,
        scale=args.scale,
        ratio=args.ratio,
        hflip=args.hflip,
        vflip=args.vflip,
        color_jitter=args.color_jitter,
        auto_augment=args.aa,
        num_aug_splits=num_aug_splits,
        interpolation=train_interpolation,
        mean=data_config['mean'],
        std=data_config['std'],
        num_workers=args.workers,
        distributed=args.distributed,
        pin_memory=args.pin_mem,
        use_multi_epochs_loader=args.use_multi_epochs_loader,
    )

    loader_eval = create_loader(
        dataset_eval,
        input_size=data_config['input_size'],
        batch_size=args.validation_batch_size_multiplier * args.batch_size,
        resize_method=args.resize_method,
        is_training=False,
        use_prefetcher=args.prefetcher,
        interpolation=data_config['interpolation'],
        mean=data_config['mean'],
        std=data_config['std'],
        num_workers=args.workers,
        distributed=args.distributed,
        crop_pct=data_config['crop_pct'],
        pin_memory=args.pin_mem,
    )

    if args.seq2seq and args.smoothing:
        train_loss_fn = LabelSmoothingSeq2SeqCrossEntropy(
            pad_idx=PAD_IDX, smoothing=args.smoothing,
            ).cuda()
    elif args.seq2seq and not args.smoothing:
        train_loss_fn = Seq2SeqCrossEntropy(pad_idx=PAD_IDX).cuda()
    elif args.smoothing:
        train_loss_fn = LabelSmoothingSequenceCrossEntropy(args.smoothing, True).cuda()
    else:
        train_loss_fn = SequenceCrossEntropy().cuda()

    # setup validate metrics
    if args.seq2seq:
        validate_loss_fn = Seq2SeqCrossEntropy(pad_idx=PAD_IDX).cuda()
        validate_accuracy_fn = Seq2SeqAccuracy(PAD_IDX)
    else:
        validate_loss_fn = SequenceCrossEntropy().cuda()
        validate_accuracy_fn = sequence_accuracy

    # setup checkpoint saver and eval metric tracking
    eval_metric = 'eval_' + args.eval_metric
    saver = None
    output_dir = ''

    if args.rank == 0:
        if args.experiment:
            exp_name = args.experiment
        else:
            exp_name = '-'.join([
                datetime.now().strftime("%Y%m%d-%H%M%S"),
                safe_model_name(args.model),
                str(data_config['input_size'][-1])
            ])
        output_dir = get_outdir(args.output if args.output else './output/train', exp_name)
        decreasing = eval_metric == 'loss'
        saver = CheckpointSaver(
            model=model, optimizer=optimizer, args=args, model_ema=None, amp_scaler=loss_scaler,
            checkpoint_dir=output_dir, recovery_dir=output_dir, decreasing=decreasing, max_history=args.checkpoint_hist)
        with open(os.path.join(output_dir, 'args.yaml'), 'w') as f: # pylint: disable=C0103, W1514
            f.write(args_text)

    if args.log_wandb and args.local_rank == 0:
        if has_wandb:
            wandb_init(
                output_dir=output_dir,
                project=args.wandb_project_prefix + os.path.split(args.output)[-1],
                name=args.experiment,
                resume='auto',
                config=args,
            )
        else:
            _logger.warning(
                "You've requested to log metrics to wandb but package not found. "
                "Metrics not being logged to wandb, try `pip install wandb`"
            )

    if args.initial_log and args.local_rank == 0:
        if clean_pred is None:
            raise ValueError('clean_pred cannot be None when specifying --initial-log')

        initial_log( # FIXME this does not work with the DB approach, probably because MontageMaker assumes certain things exists which is not initialized yet (but perhaps gets initialized in the first iter call?). Could also be something else, such as implicitly assuming .samples exists
            args, output_dir, loader_train, loader_eval, clean_pred,
            log_wandb=args.log_wandb and has_wandb,
            )

    try:
        while current_step < total_steps:
            if args.local_rank == 0:
                print(f'Completed {current_step} of {total_steps} steps. Starting new epoch.')

            current_step = train_one_epoch_minimal(
                current_step=current_step,
                model=model,
                loader_train=loader_train,
                optimizer=optimizer,
                loss_fn=train_loss_fn,
                logger=_logger,
                lr_scheduler=lr_scheduler,
                loader_eval=loader_eval,
                accuracy_fn=validate_accuracy_fn,
                validate_loss_fn=validate_loss_fn,
                output_dir=output_dir,
                log_wandb=args.log_wandb and has_wandb,
                saver=saver,
                amp_autocast=amp_autocast,
                loss_scaler=loss_scaler,
                model_ema=None,
                prefetcher=args.prefetcher,
                channels_last=args.channels_last,
                seq2seq=args.seq2seq,
                distributed=args.distributed,
                world_size=args.world_size,
                local_rank=args.local_rank,
                clip_grad=args.clip_grad,
                clip_mode=args.clip_mode,
                log_interval=args.log_interval,
                save_interval=args.save_interval,
                eval_interval=args.eval_interval,
            )

            if args.distributed and args.dist_bn in ('broadcast', 'reduce'):
                if args.local_rank == 0:
                    _logger.info("Distributing BatchNorm running means and vars")
                distribute_bn(model, args.world_size, args.dist_bn == 'reduce')

    except KeyboardInterrupt:
        pass

    # TODO maybe add a save upon completion -- currently we could miss some steps if
    # total number of steps is not divisible by `save_interval`


if __name__ == '__main__':
    main()
