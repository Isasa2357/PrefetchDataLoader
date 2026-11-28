"""Correctness checks for benchmark inputs and profiling, without speed thresholds."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from benchmarks.flowers import FlowerPhotos
from benchmarks.pipelines import on_demand
from benchmarks.resnet import BasicBlock, Bottleneck
from benchmarks.train import SyntheticImages, distribution, make_dataset, make_model, parse_args, source_for_stage
from benchmarks.train import upload_compute_overlap_pct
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

    @unittest.skipUnless(find_spec("PIL"), "optional Flowers dependencies unavailable")
    def test_flowers_decodes_on_access_and_repeats_seeded_order(self):
        from PIL import Image

        with TemporaryDirectory() as folder:
            root = Path(folder)
            for name in FlowerPhotos.classes:
                (root / name).mkdir()
                Image.new("L", (11, 5), 255).save(root / name / "one.jpg")
            dataset = FlowerPhotos(root, size=13, image_size=8, seed=42)
            same_order = FlowerPhotos(root, size=13, image_size=8, seed=42)
            self.assertEqual(dataset.samples, same_order.samples)
            self.assertEqual(len(dataset), 13)
            self.assertEqual({dataset[i][1] for i in range(5)}, set(range(5)))
            pixels, label = dataset[0]
            self.assertEqual(tuple(pixels.shape), (3, 8, 8))
            self.assertEqual(pixels.dtype, torch.float32)
            self.assertTrue(torch.all(pixels == 1))
            path, _ = dataset.samples[0]
            self.assertEqual(path.parent.name, FlowerPhotos.classes[label])
            Image.new("RGB", (5, 11), (0, 0, 0)).save(path)
            pixels, repeated_label = dataset[5]
            self.assertEqual(repeated_label, label)
            self.assertTrue(torch.all(pixels == 0))

    @unittest.skipUnless(find_spec("PIL"), "optional Flowers dependencies unavailable")
    def test_prepared_flowers_cycle_matches_disk_batches(self):
        from PIL import Image

        with TemporaryDirectory() as folder:
            root = Path(folder)
            for value, name in enumerate(FlowerPhotos.classes):
                (root / name).mkdir()
                Image.new("RGB", (5, 7), (value * 32, 0, 0)).save(root / name / "one.jpg")
            args = parse_args(["--dataset", "flowers", "--flowers-root", folder, "--stages", "C", "D", "E",
                               "--workers", "0", "--batch-size", "3", "--image-size", "8",
                               "--resident-batches", "2", "--steps", "6", "--warmup-steps", "1"])
            dataset, config = make_dataset(args)
            self.assertEqual(config["cycle_batches"], 2)
            cpu = torch.device("cpu")
            reference = list(source_for_stage("E", args, dataset, cpu))
            banks = [source_for_stage(stage, args, dataset, cpu) for stage in ("C", "D")]
        # The fixture directory is gone. Only the already collated tensors remain.
        for bank in banks:
            self.assertEqual(len(bank.batches), 2)
            self.assertEqual(len(bank), len(reference))
            for batch, expected in zip(bank, reference):
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(batch, expected)))

    def test_resnet_models_and_flowers_head(self):
        self.assertEqual(parse_args([]).model, "resnet34")
        for name, block, count, parameters in (
            ("resnet18", BasicBlock, 8, 11_179_077),
            ("resnet34", BasicBlock, 16, 21_287_237),
            ("resnet50", Bottleneck, 16, 23_518_277),
        ):
            with self.subTest(model=name):
                model = make_model(5, parse_args(["--model", name]).model)
                self.assertEqual(sum(isinstance(layer, block) for layer in model.modules()), count)
                self.assertEqual(model[-1].out_features, 5)
                self.assertEqual(sum(p.numel() for p in model.parameters()), parameters)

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

    def test_upload_overlap_counts_other_batches_and_excludes_warmup(self):
        rows = [dict(upload_start_ms=0, upload_end_ms=1, compute_start_ms=2, compute_end_ms=4),
                dict(upload_start_ms=3, upload_end_ms=5, compute_start_ms=6, compute_end_ms=8)]
        self.assertEqual(upload_compute_overlap_pct(rows), 50.0)
        self.assertIsNone(upload_compute_overlap_pct(rows[:1]))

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
