import unittest
from argparse import Namespace
from unittest.mock import Mock, patch

import torch
from torch.utils.data import IterableDataset, TensorDataset

from engine import train_one_epoch
from timmsn.data import create_loader


class TrainingBatchSizeTest(unittest.TestCase):
    def make_loader(self, samples, batch_size, **kwargs):
        dataset = TensorDataset(torch.zeros(samples, 3, 8, 8), torch.arange(samples))
        return create_loader(
            dataset, input_size=(3, 8, 8), batch_size=batch_size,
            num_workers=0, persistent_workers=False, use_prefetcher=False,
            **kwargs,
        )

    def test_oversized_training_batch_reports_sample_count_and_batch_size(self):
        for resize_method in (None, 'resize'):
            with self.subTest(resize_method=resize_method):
                with self.assertRaisesRegex(ValueError, r'2 samples.*--batch-size 3'):
                    self.make_loader(2, 3, is_training=True, resize_method=resize_method)

    def test_one_full_training_batch_logs_completion(self):
        loader = self.make_loader(2, 2, is_training=True, resize_method='resize')
        model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, 2))
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        logger = Mock()
        # The tensors are already on the model's device (CPU).
        args = Namespace(
            prefetcher=True, mixup_off_epoch=0, channels_last=False, seq2seq=False,
            distributed=False, clip_grad=None, local_rank=0, world_size=1, save_images=False,
        )

        with patch('torch.cuda.synchronize'):
            train_one_epoch(0, model, loader, optimizer, torch.nn.CrossEntropyLoss(), args, logger)

        self.assertIn('100%', logger.info.call_args.args[0])

    def test_training_stream_does_not_need_a_length(self):
        class Stream(IterableDataset):
            def __iter__(self):
                yield 1
                yield 2

        loader = create_loader(
            Stream(), input_size=(3, 8, 8), batch_size=2, is_training=True, resize_method='resize',
            num_workers=0, persistent_workers=False, use_prefetcher=False,
        )
        self.assertEqual(next(iter(loader)).tolist(), [1, 2])

    def test_evaluation_keeps_a_partial_batch(self):
        loader = self.make_loader(2, 3, is_training=False, resize_method='resize')
        self.assertEqual(len(next(iter(loader))[0]), 2)

    def test_distributed_training_uses_padded_samples_per_process(self):
        with patch('torch.distributed.get_world_size', return_value=2), \
                patch('torch.distributed.get_rank', return_value=0):
            with self.assertRaisesRegex(ValueError, r'2 samples.*--batch-size 3'):
                self.make_loader(3, 3, is_training=True, distributed=True, resize_method='resize')
            loader = self.make_loader(3, 2, is_training=True, distributed=True, resize_method='resize')
            self.assertEqual(len(loader), 1)
