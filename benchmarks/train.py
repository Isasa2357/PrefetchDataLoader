"""Compare device prefetching with the standard PyTorch training pipeline."""
import argparse
import json
import math
import os
from pathlib import Path
import platform
import statistics
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from prefetch_dataloader import DevicePrefetchDataLoader


class SyntheticImages(Dataset):
    """A deterministic, RAM-resident image bank; no disk I/O or decoding."""

    def __init__(self, size: int, bank_size: int, image_size: int, seed: int):
        self.size = size
        generator = torch.Generator().manual_seed(seed)
        self.images = torch.rand(bank_size, 3, image_size, image_size, generator=generator)
        self.labels = torch.randint(0, 10, (bank_size,), generator=generator)

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        index %= len(self.labels)
        return self.images[index], self.labels[index]


def dsconv(cin: int, cout: int, stride: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cin, 3, stride=stride, padding=1, groups=cin, bias=False),
        nn.BatchNorm2d(cin), nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


def make_model() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(16), nn.ReLU(inplace=True),
        dsconv(16, 32, 2), dsconv(32, 64, 2), dsconv(64, 128, 2),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, 10),
    )


def positive(value: str) -> int:
    n = int(value)
    if n <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def nonnegative(value: str) -> int:
    n = int(value)
    if n < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return n


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False,
        epilog="Use run_benchmark.py --venv PATH to select an existing environment.")
    p.add_argument("--device", default="auto", help="auto, cuda:0, xpu:0, or cpu (smoke test)")
    p.add_argument("--batch-size", type=positive, default=32)
    p.add_argument("--image-size", type=positive, default=224)
    p.add_argument("--bank-size", type=positive, default=128, help="number of distinct synthetic images")
    p.add_argument("--workers", type=nonnegative, default=4)
    p.add_argument("--cpu-prefetch", type=positive, default=2, help="batches per CPU worker")
    p.add_argument("--device-prefetch", type=positive, default=4)
    p.add_argument("--warmup-steps", type=positive, default=20)
    p.add_argument("--steps", type=positive, default=100, help="measured training steps per trial")
    p.add_argument("--repeats", type=positive, default=3)
    p.add_argument("--cpu-threads", type=positive, default=2)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--no-pin-memory", action="store_true")
    p.add_argument("--include-blocking", action="store_true", help="also test blocking copies")
    p.add_argument("--output", type=Path, help="write configuration and results as JSON")
    return p.parse_args(argv)


def choose_device(name: str) -> torch.device:
    if name == "auto":
        for kind in ("cuda", "xpu"):
            if hasattr(torch, kind) and getattr(torch, kind).is_available():
                return torch.device(kind, 0)
        raise ValueError("No CUDA/ROCm or XPU device available; use --device cpu for a smoke test")
    device = torch.device(name)
    if device.type == "cpu":
        return torch.device("cpu")
    if device.type not in ("cuda", "xpu"):
        raise ValueError("This benchmark supports CUDA/ROCm, XPU, and CPU")
    backend = torch.get_device_module(device)
    if not backend.is_available():
        raise ValueError(f"Device unavailable: {device}")
    index = device.index if device.index is not None else backend.current_device()
    if index >= backend.device_count():
        raise ValueError(f"Invalid device index: {index}")
    device = torch.device(device.type, index)
    backend.set_device(device)
    return device


def make_loader(args, dataset, device):
    options = dict(batch_size=args.batch_size, shuffle=False, drop_last=True,
                   num_workers=args.workers, pin_memory=device.type != "cpu" and not args.no_pin_memory,
                   generator=torch.Generator().manual_seed(args.seed))
    if args.workers:
        # Spawn also on Linux: safe after accelerator initialization and matches Windows.
        options.update(prefetch_factor=args.cpu_prefetch, persistent_workers=True,
                       multiprocessing_context="spawn")
    return DataLoader(dataset, **options)


def percentile95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def trial(args, base, device, mode, repeat):
    torch.manual_seed(args.seed)
    model = make_model().to(device).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    criterion = nn.CrossEntropyLoss()
    backend = torch.get_device_module(device) if device.type != "cpu" else None
    compute_stream = backend.current_stream(device) if backend is not None else None
    wrapper = DevicePrefetchDataLoader(base, args.device_prefetch, device) if mode == "device_prefetch" else None
    loader = wrapper if wrapper is not None else base
    fetch_ms = []
    transfer_submit_ms = []

    def step(iterator, measured=False):
        start = time.perf_counter()
        images, labels = next(iterator)
        fetched = time.perf_counter()
        if wrapper is None:
            images = images.to(device, non_blocking=mode == "non_blocking")
            labels = labels.to(device, non_blocking=mode == "non_blocking")
        transferred = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        if measured:
            fetch_ms.append((fetched - start) * 1000)
            if wrapper is None:
                transfer_submit_ms.append((transferred - fetched) * 1000)
        return loss.detach()

    try:
        iterator = iter(loader)
        for _ in range(args.warmup_steps):
            step(iterator)
        # Exclude startup/warmup. No per-step synchronization or scalar reads.
        if compute_stream is not None:
            compute_stream.synchronize()
        start = time.perf_counter()
        for _ in range(args.steps):
            loss = step(iterator, measured=True)
        # Wait for all measured training work (including dependencies on copies).
        if compute_stream is not None:
            compute_stream.synchronize()
        elapsed = time.perf_counter() - start
        final_loss = loss.item()
        if not math.isfinite(final_loss):
            raise RuntimeError(f"Non-finite training loss in {mode}")
        # End-of-epoch bookkeeping is deliberately outside the timed section.
        try:
            next(iterator)
        except StopIteration:
            pass
        else:
            raise RuntimeError("Unexpected extra batch")
    finally:
        if wrapper is not None:
            wrapper.close()
        if backend is not None:
            backend.synchronize(device)

    return dict(repeat=repeat, mode=mode, elapsed_s=elapsed,
                ms_per_step=elapsed * 1000 / args.steps,
                images_per_s=args.steps * args.batch_size / elapsed,
                host_next_mean_ms=statistics.mean(fetch_ms), host_next_p95_ms=percentile95(fetch_ms),
                host_copy_submit_mean_ms=statistics.mean(transfer_submit_ms) if transfer_submit_ms else None,
                final_loss=final_loss)


def summarize(rows, modes):
    baseline = statistics.median(r["ms_per_step"] for r in rows if r["mode"] == "non_blocking")
    result = {}
    for mode in modes:
        trials = [r for r in rows if r["mode"] == mode]
        times = [r["ms_per_step"] for r in trials]
        median = statistics.median(times)
        result[mode] = dict(median_ms_per_step=median,
                            min_ms_per_step=min(times), max_ms_per_step=max(times),
                            median_images_per_s=statistics.median(r["images_per_s"] for r in trials),
                            speedup_vs_non_blocking=baseline / median,
                            time_reduction_pct=100 * (1 - median / baseline),
                            median_host_next_mean_ms=statistics.median(r["host_next_mean_ms"] for r in trials))
    return result


def main(argv=None):
    args = parse_args(argv)
    device = choose_device(args.device)
    torch.set_num_threads(args.cpu_threads)
    # Explicit device selection also controls the accelerator used for pinning.
    if device.type != "cpu":
        torch.get_device_module(device).set_device(device)
    total_images = (args.warmup_steps + args.steps) * args.batch_size
    dataset = SyntheticImages(total_images, min(args.bank_size, total_images), args.image_size, args.seed)
    base = make_loader(args, dataset, device)
    modes = ["non_blocking", "device_prefetch"]
    if args.include_blocking:
        modes.insert(0, "blocking")
    config = vars(args).copy()
    config["output"] = str(args.output) if args.output else None
    config.update(resolved_device=str(device), torch_version=str(torch.__version__),
                  cuda_version=torch.version.cuda, hip_version=torch.version.hip,
                  device_name=torch.get_device_module(device).get_device_name(device) if device.type != "cpu" else platform.processor(),
                  platform=platform.platform(), logical_cpus=os.cpu_count(),
                  pin_memory=base.pin_memory, model="small depthwise-separable CNN",
                  dataset="synthetic RGB FP32, RAM-resident image bank", actual_bank_size=len(dataset.labels),
                  batch_mib=args.batch_size * (3 * args.image_size**2 * 4 + 8) / 2**20)
    print(json.dumps(config, indent=2), flush=True)
    if device.type == "cpu":
        print("CPU smoke test: results do not measure accelerator transfer overlap.", flush=True)
    rows = []
    for repeat in range(1, args.repeats + 1):
        # Reverse order on alternate repetitions to reduce systematic order bias.
        order = modes if repeat % 2 else list(reversed(modes))
        for mode in order:
            row = trial(args, base, device, mode, repeat)
            rows.append(row)
            print(f"[{repeat}/{args.repeats}] {mode:16s} {row['ms_per_step']:9.3f} ms/step  "
                  f"{row['images_per_s']:9.2f} images/s  host next mean/p95 "
                  f"{row['host_next_mean_ms']:.3f}/{row['host_next_p95_ms']:.3f} ms", flush=True)
    summary = summarize(rows, modes)
    print("\nMedian across trials (baseline: standard DataLoader + non_blocking=True)")
    for mode, row in summary.items():
        print(f"{mode:16s} {row['median_ms_per_step']:9.3f} ms/step  "
              f"{row['median_images_per_s']:9.2f} images/s  {row['speedup_vs_non_blocking']:.3f}x  "
              f"time reduction {row['time_reduction_pct']:+.2f}%")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(config=config, trials=rows, summary=summary), indent=2) + "\n", encoding="utf-8")
        print(f"Results: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
