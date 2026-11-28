"""Correctness checks for benchmark inputs and profiling, without speed thresholds."""
import unittest

import torch

from benchmarks.pipelines import on_demand
from benchmarks.train import SyntheticImages, distribution, parse_args, source_for_stage
from prefetch_dataloader import DevicePrefetchDataLoader


class BenchmarkPipelineTests(unittest.TestCase):
    def setUp(self):
        self.args = parse_args(["--workers", "0", "--batch-size", "3", "--warmup-steps", "2",
                                "--steps", "5", "--image-size", "4", "--bank-size", "5"])
        # Five distinct images, two prepared batches. The second batch wraps.
        self.dataset = SyntheticImages(21, 5, 4, 17, cycle_images=6)

    def check_batches(self, stage, device):
        source = source_for_stage(stage, self.args, self.dataset, device)
        baseline = source_for_stage("E", self.args, self.dataset, device)
        actual = list(source)
        self.assertEqual(len(actual), len(baseline))
        for batch, expected in zip(actual, baseline):
            for tensor, reference in zip(batch, expected):
                self.assertTrue(torch.equal(tensor.cpu(), reference))
                if stage == "C":
                    self.assertEqual(tensor.device.type, device.type)
                if stage in "BD" and device.type != "cpu":
                    self.assertTrue(tensor.is_pinned())
        return source

    def test_common_batch_order(self):
        for stage in "ABCD":
            with self.subTest(stage=stage):
                self.check_batches(stage, torch.device("cpu"))

    def test_threaded_samples_follow_batch_id_and_epoch(self):
        device = torch.device("cpu")
        source = source_for_stage("D", self.args, self.dataset, device)
        with DevicePrefetchDataLoader(source, 1, device) as loader:
            loader._profile = {}
            for _ in range(2):
                batches = list(loader)
                self.assertEqual(list(loader._profile), list(range(len(source))))
                for i, expected in enumerate(source):
                    self.assertTrue(torch.equal(batches[i][0], expected[0]))
                    sample = loader._profile[i].metrics()
                    self.assertIn(sample["ready_queue_size"], (0, 1))
                    self.assertEqual(sample["queue_empty_rate"], int(not sample["ready_queue_size"]))
                    for key in ("cpu_load_ms", "upload_submit_ms", "free_slot_wait_ms", "ready_slot_wait_ms"):
                        self.assertGreaterEqual(sample[key], 0)
                    self.assertNotIn("upload_gpu_ms", sample)
                loader._profile[-1] = None  # reset removes stale records

    def test_lookahead_profile_is_attributed_to_returned_batch(self):
        device = torch.device("cpu")
        source = source_for_stage("D", self.args, self.dataset, device)
        profile = {}
        iterator = on_demand(source, device, None, profile)
        first = next(iterator)
        self.assertEqual(list(profile), [0, 1])
        rest = list(iterator)
        self.assertEqual(len(profile), len(source))
        for batch, expected in zip([first, *rest], source):
            self.assertTrue(torch.equal(batch[0], expected[0]))

    def test_statistics_for_one_step_and_tail(self):
        self.assertEqual(set(distribution([3]).values()), {0.0, 3})
        stats = distribution(range(1, 101))
        self.assertEqual((stats["median"], stats["p95"], stats["p99"]), (50.5, 95, 99))

    def check_device_events(self, device):
        self.check_batches("C", device)
        source = self.check_batches("D", device)
        compute = torch.Stream(device=device)
        for mode in ("on_demand", "threaded"):
            profile = {}
            with DevicePrefetchDataLoader(source, 1, device) as wrapper, compute:
                wrapper._profile = profile
                loader = wrapper if mode == "threaded" else on_demand(source, device, compute, profile)
                results = [batch[0] * 2 for batch in loader]
            compute.synchronize()
            self.assertEqual(len(profile), len(source))
            for i, batch in enumerate(source):
                self.assertTrue(torch.equal(results[i].cpu(), batch[0] * 2))
                self.assertGreaterEqual(profile[i].metrics()["upload_gpu_ms"], 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA/ROCm unavailable")
    def test_cuda_profile_and_lookahead(self):
        self.check_device_events(torch.device("cuda", 0))

    @unittest.skipUnless(hasattr(torch, "xpu") and torch.xpu.is_available(), "XPU unavailable")
    def test_xpu_profile_and_lookahead(self):
        self.check_device_events(torch.device("xpu", 0))
