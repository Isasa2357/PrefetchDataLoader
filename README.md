# PrefetchDataLoader

`DevicePrefetchDataLoader` は、PyTorch で現在のバッチを学習している間に、次のバッチを CPU から GPU に転送します。ベンチマークでは、通常の非同期転送と比べて1バッチあたりの学習時間がどれだけ短くなるかを測ります。

## 使い方

画像とラベルを返す既存の `dataset` を使う例です。`prefetch_size=4` で最大4バッチを先読みします。ループで受け取る画像とラベルは指定した GPU 上にあるので、そのまま学習に使えます。

```python
from torch.utils.data import DataLoader
from prefetch_dataloader import DevicePrefetchDataLoader

base_loader = DataLoader(dataset, batch_size=32, pin_memory=True)
with DevicePrefetchDataLoader(base_loader, prefetch_size=4, device="cuda:0") as loader:
    for images, labels in loader:
        train_step(images, labels)
```

## 環境作成

Python 3.10 以上と uv 0.10 以上を用意し、リポジトリのルートで実行します。既存の `.venv-cuda` があれば再利用します。

```sh
python setup_env.py --venv .venv-cuda
uv pip install --python .venv-cuda --torch-backend=auto -e ".[flowers]"
```

## テストの実行

```sh
python run_tests.py --venv .venv-cuda
```

## パフォーマンス計測

[Flowers の画像データ](https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz) を `benchmark_dataset/` に展開し、`benchmark_dataset/flower_photos/` の下に各クラスのフォルダを置きます。次の例は ResNet-34 の比較です。`--model` を `resnet18` または `resnet50` に変えると、ほかの2モデルも同じ条件で測れます。

```sh
python run_benchmark.py --venv .venv-cuda --device cuda:0 --dataset flowers --model resnet34 --stages D --modes non_blocking threaded --workers 0 --resident-batches 8 --warmup-batches 32 --batches 96 --repeats 6
```

## 測定結果

RTX 5060 Laptop GPU で、準備済みの Flowers 画像を使った学習時間を比較しました。**1バッチは 224×224 の RGB 画像32枚（FP32）**です。8バッチを事前にピン留めし、転送と学習にかかった時間を測定しました。表は6試行の中央値です。

| モデル | 通常の非同期転送（ms/batch） | DevicePrefetchDataLoader（ms/batch） | 時間短縮率 |
| --- | ---: | ---: | ---: |
| ResNet-18 | 47.855 | 46.434 | 2.97% |
| ResNet-34 | 80.061 | 78.648 | 1.76% |
| ResNet-50 | 146.661 | 145.223 | 0.98% |

いずれのモデルでも、デバイスプリフェッチにより **1バッチあたり約1.4 ms** 短縮しました。
