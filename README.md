# PrefetchDataLoader

PyTorch の `DataLoader` をラップし、学習ループがバッチを要求する前に、専用スレッドで指定デバイスへの転送を行うデータローダーです。データ取得・転送とモデルの演算を並列化することで、データ転送に起因する待ち時間の削減を目的としています。

## 使用方法

Python 3.10～3.14、PyTorch 2.10（共通の Stream / Event API および accelerator API）が必要です。テスト用のローカル環境については、後述の uv による環境構築手順を参照してください。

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
            # バッチは指定デバイスに転送済み
            train_step(images, labels)
```

`prefetch_size` には、デバイス側で先読みするバッチ数（転送命令の発行中を含む）を指定します。

Windows や `spawn` を使用するマルチプロセス環境では、通常の DataLoader と同様に、処理のエントリーポイントを `if __name__ == "__main__":` で保護してください。DataLoader のワーカーは CPU 上の Tensor のみを生成するようにしてください。アクセラレータとマルチプロセスによるデータ読み込みを併用する場合は、`persistent_workers=True` や `spawn` / `forkserver` の利用を検討してください。

### バッチを手動で取得する場合

```python
with DevicePrefetchDataLoader(base_loader, 4, device) as loader:
    loader.reset()
    batch = next(loader)
    batch = next(loader)
```

- `reset()`：実行中のエポックがあれば停止し、キュー内の未消費バッチを破棄して、新しいエポックを開始します。
- `iter(loader)`：エポックが実行中でなければ新しく開始し、実行中であればそのエポックを継続します。すべてのバッチを消費すると `StopIteration` が発生します。
- `close()`：Uploader スレッドを停止し、キュー内のデータへの参照を解放します。ループを途中で終了する場合は、明示的に呼び出すか、コンテキストマネージャを使用してください。ただし、元の DataLoader の `next()` が既にブロックしている場合、その処理を中断することはできません。マルチプロセス環境では DataLoader の `timeout` オプションの利用を検討してください。

入力バッチは、CPU Tensor の平坦なリストまたはタプルを想定しています。出力は指定デバイス上の Tensor のリストです。ネストしたバッチ、辞書形式のバッチ、複数コンシューマーによる同時取得には対応していません。ローダーは繰り返し利用できますが、同時に実行できるエポックは1つです。

## 内部設計

### プリフェッチの管理

- 固定数の内部データスロット（DataSlot）をプールで管理し、転送命令の発行中を含めてプリフェッチするバッチ数を制限します。
- Uploader スレッドは空きスロットを取得してから、元の DataLoader から次の CPU バッチを取得します。
- 転送後のバッチを格納するキューには、エポックの終了通知または例外を格納するための枠を1つ追加しています。

### デバイス転送と同期

- CUDA（ROCm を含む）および XPU では、転送専用の Stream と非同期転送を使用します。
- バッチを取得する際は、現在の演算用 Stream に対してバッチ単位の Event の待機を設定し、`record_stream()` によって Tensor の使用先 Stream を記録します。
- 取得したバッチを別の Stream で使用する場合は、通常の PyTorch と同様に、利用側で Stream 間の依存関係と Tensor の寿命を管理する必要があります。
- その他のデバイスでは Uploader スレッド内で同期転送を行います。CPU が転送先の場合、既存の CPU Tensor はコピーせずに返します。実際に利用できるバックエンドはインストールされている PyTorch に依存します。

### メモリ管理

- 再利用するのは DataSlot のインスタンスのみです。Tensor の転送には `Tensor.to()` を使用します。
- 取得したバッチは次のバッチを取得した後も保持できます。後続の転送によってその内容が上書きされることはありません。
- `prefetch_size` はプリフェッチするバッチ数を制限するものであり、消費済みの Tensor や実行待ちの GPU 演算が使用するメモリを含めた VRAM 使用量全体の上限を保証するものではありません。
- GPU 上のバッファの事前確保は行いません。データ転送と演算を実際に並列化できるかどうかは、ハードウェア、Pinned Memory の利用状況、ワークロードに依存します。

## テスト環境の構築と実行

uv によるテスト環境は、64 ビット版 Windows（x86-64）および Linux（x86-64）を対象としています。[公式インストールガイド](https://docs.astral.sh/uv/getting-started/installation/) に従って、uv 0.10.0 以降をインストールしてください。

`.python-version` により Python 3.13 が選択されます。テスト用の依存関係グループでは PyTorch 2.10.0 にバージョンを固定しています。`src/` 配下のパッケージは uv によって編集可能モード（editable install）でインストールされるため、`PYTHONPATH` を別途設定する必要はありません。

以下のコマンドはリポジトリのルートディレクトリで実行してください。

### CPU 環境（デフォルト）

```sh
uv sync
uv run python -m unittest discover -s tests -v
```

初回の `uv sync` により、仮想環境 `.venv` とロックファイル `uv.lock` が生成されます。デフォルトでは CPU 版 PyTorch が選択されるため、GPU や CUDA Toolkit は不要です。

### NVIDIA CUDA 12.8 環境

対応する NVIDIA ドライバがインストールされている環境で実行してください。

```sh
uv sync --no-default-groups --group cu128
uv run --no-default-groups --group cu128 python -m unittest discover -s tests -v
```

インストールされた PyTorch のバージョン、CUDA のバージョン、および CUDA の利用可否は、以下のコマンドで確認できます。

```sh
uv run --no-default-groups --group cu128 python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

### Intel XPU 環境

対応する Intel GPU およびドライバが利用できる環境で実行してください。

```sh
uv sync --no-default-groups --group xpu
uv run --no-default-groups --group xpu python -m unittest discover -s tests -v
```

### バックエンドの切り替えと注意点

- 依存関係グループ `cpu`、`cu128`、`xpu` は排他的です。
- `uv sync` と `uv run` では、同じグループを指定してください。グループを指定せずに実行すると、デフォルトの CPU 環境が選択されます。
- バックエンドごとに仮想環境を分離する場合は、環境変数 `UV_PROJECT_ENVIRONMENT` に異なる環境のパスを指定してください。
- CUDA / ROCm および XPU のテストは、対応するデバイスが利用できない場合、自動的にスキップされます。なお、ROCm 専用の uv 環境設定は用意していません。
- テストには Python 標準ライブラリの `unittest` を使用するため、追加のテストフレームワークは不要です。

初回の `uv sync` が成功したら、生成された `uv.lock` をコミットすることで、間接依存関係を含めたバージョンを固定できます。以降は同じグループ指定とともに `uv sync --locked` および `uv run --locked` を使用できます。
