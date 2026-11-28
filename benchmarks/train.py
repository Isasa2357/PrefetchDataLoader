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
from prefetch_dataloader._profiling import UploadSample, timing_event
from prefetch_dataloader.util import empty_like_list_tensor

from .flowers import FlowerPhotos
from .resnet import RESNET_MODELS, make_model
from .pipelines import BatchBank, on_demand, transfer


class SyntheticImages(Dataset):
    """A deterministic, RAM-resident image bank; no disk I/O or decoding."""

    num_classes = 10

    def __init__(self, size: int, bank_size: int, image_size: int, seed: int, cycle_images: int):
        self.size = size
        self.cycle_images = cycle_images
        generator = torch.Generator().manual_seed(seed)
        self.images = torch.rand(bank_size, 3, image_size, image_size, generator=generator)
        self.labels = torch.randint(0, 10, (bank_size,), generator=generator)

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        index = index % self.cycle_images % len(self.labels)
        return self.images[index], self.labels[index]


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
    p.add_argument("--dataset", choices=["synthetic", "flowers"], default="synthetic")
    p.add_argument("--model", choices=tuple(RESNET_MODELS), default="resnet34")
    p.add_argument("--flowers-root", default="benchmark_dataset/flower_photos",
                   help="directory containing the five Flowers class folders")
    p.add_argument("--batch-size", type=positive, default=32)
    p.add_argument("--image-size", type=positive, default=224)
    p.add_argument("--bank-size", type=positive, default=128, help="number of distinct synthetic images")
    p.add_argument("--workers", type=nonnegative, default=4)
    p.add_argument("--cpu-prefetch", type=positive, default=2, help="batches per CPU worker")
    p.add_argument("--device-prefetch", type=positive, default=4)
    p.add_argument("--warmup-batches", "--warmup-steps", dest="warmup_steps", metavar="N",
                   type=positive, default=20, help="warmup batches per trial")
    p.add_argument("--batches", "--steps", dest="steps", metavar="N",
                   type=positive, default=100, help="measured batches per trial")
    p.add_argument("--repeats", type=positive, default=3)
    p.add_argument("--cpu-threads", type=positive, default=2)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--no-pin-memory", action="store_true")
    p.add_argument("--include-blocking", action="store_true", help="also test blocking copies")
    p.add_argument("--output", type=Path, help="write configuration and results as JSON")
    p.add_argument("--stages", nargs="+", type=str.upper, choices=list("ABCDE"), default=["E"])
    p.add_argument("--modes", nargs="+", type=str.lower,
                   choices=["blocking", "non_blocking", "on_demand", "threaded"],
                   help="transfer strategies for D and E (C always runs gpu_resident)")
    p.add_argument("--resident-batches", type=positive,
                   help="limit distinct batches in the common data cycle across all stages")
    p.add_argument("--profile", action="store_true", help="record diagnostic events and queue samples")
    args = p.parse_args(argv)
    if args.modes and args.include_blocking and "blocking" not in args.modes:
        p.error("--include-blocking conflicts with --modes without blocking")
    return args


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


def distribution(values):
    ordered = sorted(values)
    return dict(mean=statistics.fmean(ordered), median=statistics.median(ordered),
                stddev=statistics.pstdev(ordered), p95=ordered[math.ceil(.95 * len(ordered)) - 1],
                p99=ordered[math.ceil(.99 * len(ordered)) - 1])


def upload_compute_overlap_pct(iterations):
    """Fraction of measured upload event time covered by any measured training interval."""
    first = iterations[0]["compute_start_ms"]
    last = iterations[-1]["compute_end_ms"]
    upload_ms = overlap_ms = 0.0
    j = 0
    for row in iterations:
        begin = max(first, row["upload_start_ms"])
        end = min(last, row["upload_end_ms"])
        if end <= begin:
            continue
        upload_ms += end - begin
        while j < len(iterations) and iterations[j]["compute_end_ms"] <= begin:
            j += 1
        i = j
        while i < len(iterations) and iterations[i]["compute_start_ms"] < end:
            compute = iterations[i]
            overlap_ms += max(0.0, min(end, compute["compute_end_ms"]) - max(begin, compute["compute_start_ms"]))
            i += 1
    return 100 * overlap_ms / upload_ms if upload_ms else None


def stage_modes(stage, args):
    if stage == "A":
        return ["cpu_loader"]
    if stage == "B":
        return ["to", "copy_"]
    if stage == "C":
        return ["gpu_resident"]
    if args.modes:
        return list(dict.fromkeys(args.modes))
    modes = ["non_blocking", "on_demand", "threaded"]
    if stage == "D" or args.include_blocking:
        modes.insert(0, "blocking")
    return modes


def trial(args, source, device, stage, mode, repeat, num_classes=10):
    training = stage in "CDE"
    accelerator = stage != "A" and device.type != "cpu"
    stream = torch.accelerator.current_stream(device) if accelerator else None
    memory = torch.accelerator.memory
    if accelerator and args.profile:
        memory.empty_cache()
    if training:
        torch.manual_seed(args.seed)
        model = make_model(num_classes, args.model).to(device).train()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        criterion = nn.CrossEntropyLoss()
    buffers = empty_like_list_tensor(source.batches[0], device) if mode == "copy_" else None
    direct_copy = mode in ("to", "copy_", "non_blocking", "blocking")
    profile = {} if args.profile else None
    wrapper = None
    if mode == "threaded":
        wrapper = DevicePrefetchDataLoader(source, args.device_prefetch, device)
        wrapper._profile = profile
        loader = wrapper
    elif mode == "on_demand":
        loader = on_demand(source, device, stream, profile)
    else:
        loader = source

    iterations = []
    compute_events = []
    peak = {}
    loss = None
    origin = timing_event(stream) if args.profile and stream is not None else None
    try:
        iterator = iter(loader)
        for index in range(args.warmup_steps + args.steps):
            measured = index >= args.warmup_steps
            if index == args.warmup_steps:
                if stream is not None:
                    stream.synchronize()
                    if args.profile:
                        memory.reset_peak_memory_stats(device)
                started = time.perf_counter()

            before = time.perf_counter()
            batch = next(iterator)
            fetched = time.perf_counter()
            if direct_copy:
                sample = UploadSample() if args.profile else None
                if args.profile:
                    profile[index] = sample
                batch = transfer(batch, device, mode != "blocking", stream, sample, buffers)
                copied = time.perf_counter()
            if training:
                timed_compute = args.profile and stream is not None
                if timed_compute:
                    compute_start = timing_event(stream)
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(batch[0]), batch[1])
                loss.backward()
                optimizer.step()
                if timed_compute:
                    compute_end = timing_event(stream)
                    if measured:
                        compute_events.append((compute_start, compute_end))

            if measured:
                row = dict(step=index - args.warmup_steps, data_id=index,
                           host_next_ms=(fetched - before) * 1000,
                           host_iteration_ms=(time.perf_counter() - before) * 1000)
                if direct_copy:
                    row["host_copy_submit_ms"] = (copied - fetched) * 1000
                iterations.append(row)
        if stream is not None:
            # Includes all transfer dependencies of the measured batches.
            stream.synchronize()
        elapsed = time.perf_counter() - started
        if accelerator and args.profile:
            peak = dict(peak_allocated_memory=memory.max_memory_allocated(device),
                        peak_reserved_memory=memory.max_memory_reserved(device))
        final_loss = loss.detach().item() if training else None
        if training and not math.isfinite(final_loss):
            raise RuntimeError(f"Non-finite training loss in {mode}")
        if next(iterator, None) is not None:
            raise RuntimeError("Unexpected extra batch")
    finally:
        if wrapper is not None:
            wrapper.close()
        if accelerator:
            torch.get_device_module(device).synchronize(device)

    for row in iterations:
        if profile is not None and row["data_id"] in profile:
            sample = profile[row["data_id"]]
            row.update(sample.metrics())
            if sample.start is not None:
                row["upload_start_ms"] = origin.elapsed_time(sample.start)
                row["upload_end_ms"] = origin.elapsed_time(sample.end)
        if compute_events:
            step = row["step"]
            begin, end = compute_events[step]
            row["compute_start_ms"] = origin.elapsed_time(begin)
            row["compute_end_ms"] = origin.elapsed_time(end)
            row["compute_gpu_ms"] = begin.elapsed_time(end)
            if step:
                row["compute_gap_gpu_ms"] = compute_events[step - 1][1].elapsed_time(begin)

    coordinates = {"step", "data_id", "upload_start_ms", "upload_end_ms",
                   "compute_start_ms", "compute_end_ms"}
    keys = set().union(*(row.keys() for row in iterations)) - coordinates
    stats = {key: distribution([row[key] for row in iterations if key in row])
             for key in sorted(keys)}
    result = dict(stage=stage, mode=mode, repeat=repeat, profiled=args.profile,
                  elapsed_s=elapsed, ms_per_step=elapsed * 1000 / args.steps,
                  images_per_s=args.steps * args.batch_size / elapsed,
                  host_next_mean_ms=stats["host_next_ms"]["mean"],
                  host_next_p95_ms=stats["host_next_ms"]["p95"],
                  host_copy_submit_mean_ms=stats.get("host_copy_submit_ms", {}).get("mean"),
                  iterations=iterations, statistics=stats, final_loss=final_loss, **peak)
    if "queue_empty_rate" in stats:
        result["queue_empty_rate"] = stats["queue_empty_rate"]["mean"]
    if compute_events and "upload_gpu_ms" in stats:
        result["upload_compute_overlap_pct"] = upload_compute_overlap_pct(iterations)
    if stage == "B" and accelerator:
        nbytes = sum(t.numel() * t.element_size() for t in source.batches[0])
        result["effective_gib_per_s"] = nbytes * args.steps / elapsed / 2**30
    return result


def summarize(rows):
    summary = {}
    for stage in dict.fromkeys(row["stage"] for row in rows):
        stage_rows = [row for row in rows if row["stage"] == stage]
        baselines = [r["ms_per_step"] for r in stage_rows if r["mode"] == "non_blocking"]
        summary[stage] = {}
        for mode in dict.fromkeys(row["mode"] for row in stage_rows):
            trials = [r for r in stage_rows if r["mode"] == mode]
            times = [r["ms_per_step"] for r in trials]
            dist = distribution(times)
            entry = dict(ms_per_step=dist, median_ms_per_step=dist["median"],
                         min_ms_per_step=min(times), max_ms_per_step=max(times),
                         median_images_per_s=statistics.median(r["images_per_s"] for r in trials))
            if baselines:
                baseline = statistics.median(baselines)
                entry.update(speedup_vs_non_blocking=baseline / dist["median"],
                             time_reduction_pct=100 * (1 - dist["median"] / baseline))
            if "effective_gib_per_s" in trials[0]:
                entry["median_effective_gib_per_s"] = statistics.median(r["effective_gib_per_s"] for r in trials)
            summary[stage][mode] = entry
    return summary


def source_for_stage(stage, args, dataset, device):
    if stage in "AE":
        return make_loader(args, dataset, device)
    return BatchBank(dataset, args.batch_size, device if stage == "C" else torch.device("cpu"),
                     args.warmup_steps + args.steps, pinned=stage in "BD" and device.type != "cpu")


def make_dataset(args):
    steps = args.warmup_steps + args.steps
    if args.dataset == "flowers":
        try:
            from PIL import __version__ as pillow_version
            import numpy
        except ImportError as exc:
            raise SystemExit("Install the optional [flowers] dependencies before running the benchmark") from exc
        cycle = args.resident_batches
        if cycle is None and any(stage in "BCD" for stage in args.stages):
            cycle = 8  # Bound the default prepared bank on both host and device.
        cycle = min(steps, cycle or steps)
        dataset = FlowerPhotos(Path(args.flowers_root), steps * args.batch_size, args.image_size,
                              args.seed, cycle_images=cycle * args.batch_size)
        return dataset, dict(flowers_root=str(dataset.root), jpeg_count=len(dataset.samples), cycle_batches=cycle,
                             classes=dataset.classes, pillow_version=pillow_version, numpy_version=numpy.__version__,
                             preprocessing="JPEG -> RGB -> bilinear square resize -> CHW float32 [0,1]")
    bank_size = min(args.bank_size, steps * args.batch_size)
    # Smallest whole-batch period preserving the original sample order.
    cycle = min(steps, bank_size // math.gcd(bank_size, args.batch_size))
    if args.resident_batches is not None:
        cycle = min(cycle, args.resident_batches)
    cycle_images = cycle * args.batch_size
    dataset = SyntheticImages(steps * args.batch_size, min(bank_size, cycle_images),
                              args.image_size, args.seed, cycle_images)
    return dataset, dict(cycle_batches=cycle, actual_bank_size=len(dataset.labels))


def main(argv=None):
    args = parse_args(argv)
    device = choose_device(args.device)
    torch.set_num_threads(args.cpu_threads)
    if device.type != "cpu":
        torch.get_device_module(device).set_device(device)
    dataset, dataset_config = make_dataset(args)
    config = vars(args).copy()
    config.update(dataset_config)
    config.update(output=str(args.output) if args.output else None,
                  resolved_device=str(device), torch_version=str(torch.__version__),
                  cuda_version=torch.version.cuda, hip_version=torch.version.hip,
                  device_name=torch.get_device_module(device).get_device_name(device) if device.type != "cpu" else platform.processor(),
                  platform=platform.platform(), logical_cpus=os.cpu_count(),
                  loader_pin_memory=device.type != "cpu" and not args.no_pin_memory,
                  bank_pinned=device.type != "cpu" and any(stage in "BD" for stage in args.stages),
                  num_classes=dataset.num_classes,
                  batch_mib=args.batch_size * (3 * args.image_size**2 * 4 + 8) / 2**20)
    print(json.dumps(config, indent=2), flush=True)
    if device.type == "cpu":
        print("CPU smoke test: results do not measure accelerator transfer overlap.", flush=True)
    rows = []
    for stage in dict.fromkeys(args.stages):
        source = source_for_stage(stage, args, dataset, device)
        modes = stage_modes(stage, args)
        for repeat in range(1, args.repeats + 1):
            order = modes if repeat % 2 else reversed(modes)
            for mode in order:
                row = trial(args, source, device, stage, mode, repeat, dataset.num_classes)
                rows.append(row)
                print(f"[{repeat}/{args.repeats}] {stage} {mode:16s} {row['ms_per_step']:9.3f} ms/batch  "
                      f"{row['images_per_s']:9.2f} images/s", flush=True)
        del source  # release persistent workers or resident bank before the next stage
    summary = summarize(rows)
    for stage, modes in summary.items():
        for mode, result in modes.items():
            print(f"{stage} {mode:16s} median {result['median_ms_per_step']:.3f} ms/batch", flush=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(dict(schema_version=2, config=config, trials=rows,
                                               summary=summary), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Results: {args.output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
