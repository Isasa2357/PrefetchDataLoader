import threading
import unittest
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset

from prefetch_dataloader import DevicePrefetchDataLoader
from prefetch_dataloader.util import empty_like_list_tensor, upload_list_tensor


class FailingDataset(Dataset):
    def __len__(self):
        return 4

    def __getitem__(self, index):
        if index == 2:
            raise ValueError("dataset failure")
        return (torch.tensor(index),)


class PrefetchTests(unittest.TestCase):
    def make_loader(self, size=11, prefetch_size=2, **kwargs):
        ds = TensorDataset(torch.arange(size), torch.arange(size) * 2)
        return DevicePrefetchDataLoader(
            DataLoader(ds, batch_size=3, **kwargs), prefetch_size, "cpu"
        )

    def check_epoch(self, loader, size=11):
        batches = list(loader)
        if size:
            self.assertEqual(torch.cat([b[0] for b in batches]).tolist(), list(range(size)))
            self.assertEqual(torch.cat([b[1] for b in batches]).tolist(), [2*i for i in range(size)])
        else:
            self.assertEqual(batches, [])
        self.assertIsNone(loader._uploader)
        with self.assertRaises(StopIteration):
            next(loader)

    def test_order_partial_batch_and_repeated_epochs(self):
        for slots in (1, 2, 8):
            with self.subTest(slots=slots), self.make_loader(prefetch_size=slots) as loader:
                self.assertEqual(len(loader), 4)
                self.check_epoch(loader)
                self.check_epoch(loader)

    def test_empty_and_single_batch(self):
        for size in (0, 1):
            with self.make_loader(size=size) as loader:
                self.check_epoch(loader, size)

    def test_explicit_reset_and_retained_batches(self):
        with self.make_loader(prefetch_size=1) as loader:
            loader.reset()
            first = next(loader)
            self.assertEqual(first[0].tolist(), [0, 1, 2])
            self.assertEqual(next(iter(loader))[0].tolist(), [3, 4, 5])
            self.assertEqual(first[0].tolist(), [0, 1, 2])
            loader.reset()
            self.check_epoch(loader)

    def test_close_when_queue_full(self):
        with self.make_loader(prefetch_size=1) as loader:
            loader.reset()
            worker = loader._uploader
            loader.close()
            self.assertFalse(worker.is_alive())
            loader.close()
            self.check_epoch(loader)

    def test_worker_error(self):
        with DevicePrefetchDataLoader(DataLoader(FailingDataset(), batch_size=1), 1, "cpu") as loader:
            iterator = iter(loader)
            self.assertEqual(next(iterator)[0].item(), 0)
            self.assertEqual(next(iterator)[0].item(), 1)
            with self.assertRaises(RuntimeError) as caught:
                next(iterator)
            self.assertIsInstance(caught.exception.__cause__, ValueError)
            self.assertIsNone(loader._uploader)

    def test_invalid_batch_and_prefetch_size(self):
        with DevicePrefetchDataLoader(DataLoader(torch.arange(3)), 1, "cpu") as loader:
            with self.assertRaises(RuntimeError) as caught:
                next(iter(loader))
            self.assertIsInstance(caught.exception.__cause__, TypeError)
        with self.assertRaises(ValueError):
            DevicePrefetchDataLoader(DataLoader(torch.arange(3)), 0, "cpu")

    def test_multiprocess_dataloader(self):
        with self.make_loader(num_workers=2, persistent_workers=True) as loader:
            self.check_epoch(loader)
            self.check_epoch(loader)

    def test_uploader_thread_and_bounded_pull(self):
        called = threading.Event()
        threads = []
        def upload(batch, device, non_blocking):
            threads.append(threading.current_thread())
            called.set()
            return upload_list_tensor(batch, device, non_blocking)
        with patch("prefetch_dataloader.dataloader.upload_list_tensor", side_effect=upload):
            with self.make_loader(prefetch_size=1) as loader:
                loader.reset()
                self.assertTrue(called.wait(5))
                self.assertEqual(len(threads), 1)
                self.assertIs(threads[0], loader._uploader)
                self.check_epoch(loader)

    def test_utilities(self):
        source = [torch.ones(3)]
        self.assertEqual(empty_like_list_tensor(source, torch.device("cpu"))[0].shape, source[0].shape)
        self.assertTrue(torch.equal(upload_list_tensor(source, torch.device("cpu"), False)[0], source[0]))

    def check_accelerator(self, device):
        dataset = TensorDataset(torch.arange(11, dtype=torch.float32), torch.arange(11))
        base = DataLoader(dataset, batch_size=3, pin_memory=True)
        with DevicePrefetchDataLoader(base, 2, device) as loader:
            compute = torch.Stream(device=device)
            with compute:
                batches = list(loader)
                result = torch.cat([b[0] * 2 for b in batches])
            compute.synchronize()
            self.assertEqual(result.cpu().tolist(), [2*i for i in range(11)])
            self.assertTrue(all(b[0].device.type == device for b in batches))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm unavailable")
    def test_cuda(self):
        self.check_accelerator("cuda")

    @unittest.skipUnless(hasattr(torch, "xpu") and torch.xpu.is_available(), "XPU unavailable")
    def test_xpu(self):
        self.check_accelerator("xpu")


if __name__ == "__main__":
    unittest.main()
