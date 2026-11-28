# PrefetchDataLoader

A threaded wrapper around PyTorch's DataLoader that moves batches to the
target device before the training loop requests them.

## Usage

Requires Python 3.10–3.14 and PyTorch 2.10 (unified Stream/Event and
accelerator APIs). For a local test environment, see the uv setup below.

```python
import torch
from torch.utils.data import DataLoader
from prefetch_dataloader import DevicePrefetchDataLoader

base_loader = DataLoader(
    dataset,
    batch_size=32,
    num_workers=4,
    pin_memory=True,
    persistent_workers=True,
)
device = torch.device("cuda:0")

with DevicePrefetchDataLoader(base_loader, prefetch_size=4, device=device) as loader:
    for epoch in range(num_epochs):
        for images, labels in loader:
            # Already on the target device.
            train_step(images, labels)
```

Use the usual multiprocessing entry-point guard on Windows or with spawn.
Dataset workers should produce CPU tensors only. For multi-process loading,
consider persistent workers or spawn/forkserver when using accelerators.

For manual iteration:

```python
with DevicePrefetchDataLoader(base_loader, 4, device) as loader:
    loader.reset()
    batch = next(loader)
    batch = next(loader)
```

- `reset()` stops any active epoch, discards its queued batches, and starts a
  new epoch. `iter(loader)` starts an epoch if inactive; otherwise it continues
  the current one. Exhaustion raises StopIteration.
- `close()` stops the uploader and drops queued references. Use it after an
  early break or use the context manager. It cannot interrupt a DataLoader
  `next()` that is already blocked (consider DataLoader's timeout option
  when using workers).
- The wrapper accepts a flat list or tuple of CPU tensors, and returns a list
  of device tensors. Nested batches, dictionaries and concurrent consumers
  are not supported. The loader is reusable, but has only one active epoch
  at a time.

## Design

- A fixed-size pool of private data slots limits outstanding prefetched
  batches, including batches whose transfers are being submitted.
- The uploader obtains a slot before pulling the next CPU batch. The ready
  queue has one extra position for the end-of-epoch or exception message.
- CUDA (including ROCm) and XPU use a dedicated transfer stream and
  non-blocking copies. The consumer waits on the individual batch event
  on its current compute stream, then records tensor usage on that stream.
  If a batch is used on another stream, the caller must handle that stream's
  dependencies and tensor lifetime as usual.
- Other devices use blocking copies in the uploader thread (CPU is a
  no-copy fast path for existing CPU tensors); their actual backend support
  depends on the installed PyTorch.
- Only slot objects are pooled. Each transfer uses Tensor.to; returned
  batches may be retained, and subsequent transfers do not overwrite them.
  The prefetch size does not impose a hard limit on total VRAM in use,
  including consumed tensors or pending GPU computation.
- No GPU buffer preallocation is performed. Actual overlap depends on
  hardware, pinned host memory and workload.

## Tests

The uv test configuration targets 64-bit Windows (x86-64) and Linux
(x86-64). Install uv 0.10.0 or later from the
[official installation guide](https://docs.astral.sh/uv/getting-started/installation/).

Python 3.13 is selected by `.python-version`. PyTorch 2.10.0 is pinned
in the test dependency groups. The package under `src/` is installed in
editable mode by uv; no PYTHONPATH setting is needed.

### CPU (default)

From the repository root:

```sh
uv sync
uv run python -m unittest discover -s tests -v
```

The first sync creates `.venv` and `uv.lock`. The CPU-only PyTorch
wheel is selected by default. No GPU or CUDA toolkit is required.

### NVIDIA CUDA 12.8

With a compatible NVIDIA driver:

```sh
uv sync --no-default-groups --group cu128
uv run --no-default-groups --group cu128 python -m unittest discover -s tests -v
```

Check the selected PyTorch build and device availability:

```sh
uv run --no-default-groups --group cu128 python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

### Intel XPU

With a supported Intel GPU and driver:

```sh
uv sync --no-default-groups --group xpu
uv run --no-default-groups --group xpu python -m unittest discover -s tests -v
```

The groups `cpu`, `cu128`, and `xpu` are mutually exclusive. Use the
same group flags with both `uv sync` and `uv run`; running uv without
flags again selects CPU. To keep a separate environment, set
`UV_PROJECT_ENVIRONMENT` to a different environment path.

CUDA/ROCm and XPU tests are automatically skipped if the respective device
is unavailable. A ROCm-specific environment is not configured here.
`unittest` is part of Python's standard library, so no additional test
runner is needed.

After a successful first sync, commit the generated `uv.lock` to pin
transitive dependencies as well. Subsequent runs can use `uv sync --locked`
and `uv run --locked` with the same group flags.
