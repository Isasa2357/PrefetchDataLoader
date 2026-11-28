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

Windows および Linux（x86-64）を想定しています。[公式インストールガイド](https://docs.astral.sh/uv/getting-started/installation/) に従って uv 0.10.0 以降をインストールし、PATH から実行できるようにしてください。新しい GPU やドライバへの対応のため、uv は最新版を推奨します。

### セットアップスクリプト（推奨）

リポジトリのルートディレクトリで、以下を実行してください。Windows と Linux で共通の手順です。

```sh
python setup_env.py
```

Linux などで `python` コマンドがない場合は `python3` を使用してください。スクリプトの実行には Python 3.10 以降が必要です。uv から起動することもできます（プロジェクト同期を行わないため `--no-project` を指定します）。

```sh
uv run --no-project --python 3.13 setup_env.py
```

スクリプトは以下の処理を行います。

1. `.python-version` に指定された Python（デフォルトは 3.13）で仮想環境 `.venv` を作成します。
2. `uv pip install --torch-backend=auto -e .` に相当する処理を実行し、対応する PyTorch とライブラリ本体をインストールします。ライブラリ本体は編集可能モード（editable install）でインストールします。
3. テスト実行を指定された場合は、作成した仮想環境の Python を直接実行します。

Windows と Linux の仮想環境内の Python のパスはスクリプトが判別します。仮想環境の有効化や `PYTHONPATH` の設定は不要です。すべてのコマンドはスクリプトのあるリポジトリを基準に実行します。

### テストの実行

環境構築とテストをまとめて実行する場合：

```sh
python setup_env.py --test
```

既に構築済みの環境でテストのみを実行する場合：

```sh
python setup_env.py --test-only
```

`--test-only` はパッケージのインストールや同期を行いません。対応するデバイスが利用できない場合、CUDA / ROCm および XPU のテストは自動的にスキップされます。テストには Python 標準ライブラリの `unittest` を使用します。

### バックエンドと仮想環境の指定

デフォルトでは `--torch-backend=auto` を使用します。uv が GPU とドライバを検出し、利用できる PyTorch の配布インデックスを選択します。自動検出の対応範囲は uv のバージョン、OS、ドライバ、および PyTorch の配布状況に依存します。自動選択で意図した結果が得られない場合は、バックエンドを明示してください。

```sh
# CPU
python setup_env.py --torch-backend=cpu --venv .venv-cpu --test

# Intel XPU
python setup_env.py --torch-backend=xpu --venv .venv-xpu --test

# CUDA のバージョンを明示する場合（例：CUDA 12.8）
python setup_env.py --torch-backend=cu128 --venv .venv-cu128 --test
```

別の環境でテストのみを実行する場合：

```sh
python setup_env.py --venv .venv-xpu --test-only
```

公式配布の CUDA 版と XPU 版は別々の PyTorch ビルドなので、両方のバックエンドを検証する場合は仮想環境を分離してください。ROCm 版 PyTorch は AMD GPU を `torch.cuda` API で扱います。

### スクリプトのオプション

| オプション | 説明 |
| --- | --- |
| `--python VERSION` | 仮想環境で使用する Python のバージョン。省略時は `.python-version` を参照 |
| `--venv PATH` | 仮想環境のパス。省略時は `.venv`。相対パスはリポジトリのルート基準 |
| `--torch-backend BACKEND` | PyTorch のバックエンド。省略時は `auto` |
| `--test` | インストール成功後にテストを実行 |
| `--test-only` | 既存環境でテストだけを実行 |
| `--recreate` | 既存の仮想環境を削除して再作成 |
| `--help` | 使用方法を表示 |

既存の仮想環境はデフォルトでは上書きしません。再構築する場合は、その環境の内容が削除されることを確認の上、以下を実行してください。

```sh
python setup_env.py --recreate --test
```

再構築対象の仮想環境内からスクリプトを実行することはできません。対象環境を無効化し、別の Python から実行してください。仮想環境ではない既存ディレクトリは `--recreate` を指定しても削除しません。

### 手動で環境を構築する場合

従来の uv コマンドを直接実行する方法も利用できます。新規の `.venv` に対してリポジトリのルートで実行してください。

```sh
uv venv --python 3.13
uv pip install --torch-backend=auto -e .
uv run --no-sync python -m unittest discover -s tests -v
```

`pyproject.toml` の `[tool.uv.pip]` に `torch-backend = "auto"` を設定しています。`--torch-backend` は `uv pip` 系のコマンドのみで有効であり、`uv sync` による通常のプロジェクト同期では使用できません。通常の `uv run` によって選択済みの PyTorch が置き換えられる可能性があるため、手動でテストする場合は `--no-sync` を指定してください。

### インストール結果と再現性

デフォルト環境にインストールされた PyTorch のバージョンとデバイスの利用可否を確認できます。

```sh
uv run --no-sync python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda, torch.cuda.is_available()); print('ROCm:', torch.version.hip); print('XPU:', torch.xpu.is_available())"
```

PyTorch の依存条件は 2.10 以降です。CUDA のバージョンは固定していません。過去のテスト環境は Python 3.13 / PyTorch 2.10.0 です。特定の版で再現する場合は、対応するインデックスにその版が存在することを確認し、新規環境で例えば次を実行してください。

```sh
uv pip install --torch-backend=auto -e . "torch==2.10.0"
```

バックエンドによって配布されるビルドが異なるため、この環境構築方法では `uv.lock` の生成・更新は行いません。実験時は使用した PyTorch のバージョンとバックエンドを記録してください。

参考：[uv の PyTorch 連携ガイド](https://docs.astral.sh/uv/guides/integration/pytorch/#automatic-backend-selection)
