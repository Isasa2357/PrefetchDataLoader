# PrefetchDataLoader

PyTorch の `DataLoader` をラップし、学習ループがバッチを要求する前に、専用スレッドで指定デバイスへの転送を行うデータローダーです。データ取得・転送とモデルの演算を並列化することで、データ転送に起因する待ち時間の削減を目的としています。

## 使用方法

Python 3.10～3.14、PyTorch 2.10 以降（共通の Stream / Event API および accelerator API）が必要です。テスト用のローカル環境については、後述の uv による環境構築手順を参照してください。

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

Windows（x86-64）および Linux（x86-64）を想定しています。[公式インストールガイド](https://docs.astral.sh/uv/getting-started/installation/) に従って uv 0.10.0 以降をインストールしてください。新しい GPU やドライバへの対応のため、uv は最新版を推奨します。

`.python-version` により Python 3.13 が選択されます。PyTorch は 2.10 以降とし、CUDA のバージョンやバックエンドをプロジェクト側で固定しません。自動選択された配布先に対応する PyTorch のビルドが必要です。

### 自動選択（推奨）

リポジトリのルートディレクトリで、新規の仮想環境を作成し、パッケージを編集可能モードでインストールします。

```sh
uv venv --python 3.13
uv pip install --torch-backend=auto -e .
uv run --no-sync python -m unittest discover -s tests -v
```

`pyproject.toml` の `[tool.uv.pip]` に `torch-backend = "auto"` を設定しているため、インストール時のオプションは省略することもできます。

uv は利用可能な GPU とドライバを検出し、対応する PyTorch の配布インデックスを選択します。対応するアクセラレータが検出されなければ CPU 版を選択します。自動検出には uv のバージョン、OS、ドライバ、および PyTorch の配布状況による制約があります。自動選択でインストールできない場合は、下記の手順でバックエンドを明示してください。

`--torch-backend` は `uv pip` 系のコマンドのみで有効です。このため、環境構築には `uv sync` ではなく `uv venv` と `uv pip install` を使用します。テスト実行時も `uv run --no-sync` を指定し、通常のプロジェクト同期によって選択済みの PyTorch が置き換えられることを防いでください。この手順では `uv.lock` の生成・更新は行いません。

### インストール結果の確認

```sh
uv run --no-sync python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda, torch.cuda.is_available()); print('ROCm:', torch.version.hip); print('XPU:', torch.xpu.is_available())"
```

ROCm 版 PyTorch では AMD GPU も `torch.cuda` API で扱います。テストでは、利用できないデバイスに対応するテストが自動的にスキップされます。

### バックエンドを明示する場合

自動選択が意図した結果にならない場合や、特定のバックエンドでテストする場合は、新しい仮想環境で以下のいずれかを実行してください。

CPU 版：

```sh
uv pip install --torch-backend=cpu -e .
```

Intel XPU 版（対応する Intel GPU とドライバが必要）：

```sh
uv pip install --torch-backend=xpu -e .
```

CUDA の特定バージョンを選択する場合（例：CUDA 12.8）：

```sh
uv pip install --torch-backend=cu128 -e .
```

いずれの環境でも、テスト実行方法は共通です。

```sh
uv run --no-sync python -m unittest discover -s tests -v
```

公式配布の CUDA 版と XPU 版は別々の PyTorch ビルドです。同じ仮想環境に両方をインストールするのではなく、必要に応じて環境を分離してください。例えば既存の CUDA 用環境を残したまま XPU 用環境を作るには、次のようにします。

```sh
uv venv --python 3.13 .venv-xpu
uv pip install --python .venv-xpu --torch-backend=xpu -e .
```

XPU 用環境のテストを実行する場合：

Windows (PowerShell):

```powershell
.\.venv-xpu\Scripts\python.exe -m unittest discover -s tests -v
```

Linux:

```sh
.venv-xpu/bin/python -m unittest discover -s tests -v
```

既存の `.venv` でバックエンドを変更する場合、既に入っている PyTorch が依存条件を満たすと再インストールされないことがあります。必要な環境を保存した上で、`uv venv --clear --python 3.13` で仮想環境を作り直し、インストールから実行してください（`--clear` は既存の仮想環境の内容を削除します）。

### バージョンと再現性

PyTorch は自動選択されたインデックスから 2.10 以降の対応ビルドをインストールします。過去のテスト環境は Python 3.13 / PyTorch 2.10.0 です。特定の PyTorch バージョンで再現したい場合は、その版が選択されたインデックスに存在することを確認し、例えば新規環境で以下を実行してください。

```sh
uv pip install --torch-backend=auto -e . "torch==2.10.0"
```

テストに使用した実際の PyTorch バージョンは上記の確認コマンドで記録できます。バックエンドに依存するため、単一のロックファイルで全環境の同一ビルドを固定する構成にはしていません。

テストには Python 標準ライブラリの `unittest` を使用するため、追加のテストフレームワークは不要です。

参考：[uv の PyTorch 連携ガイド](https://docs.astral.sh/uv/guides/integration/pytorch/#automatic-backend-selection)
