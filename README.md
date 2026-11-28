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

## 環境構築とテスト

Windows および Linux（x86-64）を想定しています。[公式インストールガイド](https://docs.astral.sh/uv/getting-started/installation/) に従って uv 0.10.0 以降をインストールし、PATH から実行できるようにしてください。スクリプトの実行には Python 3.10 以降が必要です。

### 1. 環境のセットアップ

リポジトリのルートディレクトリで実行します。

```sh
python setup_env.py
```

Linux などで `python` コマンドがない場合は `python3` を使用してください。uv から起動する場合は次のようにします。

```sh
uv run --no-project --python 3.13 setup_env.py
```

`setup_env.py` は環境構築のみを行い、テストは実行しません。

- 対象の仮想環境がない場合は、`.python-version` の Python（デフォルトは 3.13）を使用して作成します。
- 対象の仮想環境が既にある場合は、削除・再作成せず、その環境の Python を再利用します。
- `uv pip install --torch-backend=auto -e ".[test]"` に相当する処理を、対象環境の Python を明示して実行します。ライブラリ本体は editable install でインストールし、PyTorch の NumPy 初期化警告を防ぐため、テスト用の追加依存関係として NumPy もインストールします。ライブラリ本体の必須依存関係には NumPy を追加していません。互換性のある既存パッケージは通常そのまま利用されますが、依存条件を満たさない場合は更新されることがあります。

`uv sync` や強制的な再インストールは行いません。既存の仮想環境があれば、同じセットアップコマンドを再実行できます。NumPy だけを追加する場合は、対象環境を指定して `uv pip install --python .venv-cuda numpy` のように実行してください。

### 2. テストの実行

環境構築とは別に、以下を実行します。

```sh
python run_tests.py
```

`run_tests.py` は対象仮想環境の Python から `python -m unittest discover -s tests -v` を実行します。仮想環境の作成、パッケージのインストール、同期は一切行いません。対象環境が存在しない場合はエラーで終了します。依存関係が不足している場合はテストが失敗しますので、別途セットアップを行ってください。

Windows と Linux で異なる仮想環境内の Python のパスはスクリプトが判別します。仮想環境の有効化や `PYTHONPATH` の設定は不要です。CUDA / ROCm および XPU のテストは、対応デバイスが利用できない場合は自動的にスキップされます。

### 既存の仮想環境の指定

両スクリプトとも、対象環境のパスは次の優先順位で決定します。

1. `--venv PATH` の明示指定
2. 環境変数 `UV_PROJECT_ENVIRONMENT`
3. リポジトリ直下の `.venv`

相対パスはリポジトリのルートを基準に解決します。別の場所に作成済みの環境がある場合は、例えば次のように指定します。

```sh
python setup_env.py --venv .venv-custom
python run_tests.py --venv .venv-custom
```

誤って別プロジェクトの環境を変更しないように、有効化されている仮想環境（`VIRTUAL_ENV`）は自動では選択しません。その環境を利用する場合は `--venv` で指定してください。

### PyTorch バックエンドの指定

デフォルトは `--torch-backend=auto` です。uv が GPU とドライバを検出し、対応する PyTorch の配布インデックスを選択します。検出の対応範囲は uv のバージョン、OS、ドライバ、および PyTorch の配布状況に依存します。

バックエンドを明示して新しい環境を構築する場合：

```sh
python setup_env.py --torch-backend=cpu --venv .venv-cpu
python setup_env.py --torch-backend=xpu --venv .venv-xpu
python setup_env.py --torch-backend=cu128 --venv .venv-cu128
```

テストは必要な環境を指定して別途実行します。

```sh
python run_tests.py --venv .venv-xpu
```

公式配布の CUDA 版と XPU 版は別々の PyTorch ビルドです。既存環境の PyTorch が依存条件を満たす場合、バックエンドを指定してもそのまま利用されることがあります。バックエンドを切り替える場合は、異なる環境パスを指定して新規構築するか、必要に応じて明示的に再構築してください。ROCm 版 PyTorch は AMD GPU を `torch.cuda` API で扱います。

### セットアップのオプション

| オプション | 説明 |
| --- | --- |
| `--python VERSION` | 新規環境の Python バージョン。省略時は `.python-version` を参照。既存環境の再利用時は指定しない |
| `--venv PATH` | 対象仮想環境のパス |
| `--torch-backend BACKEND` | PyTorch のバックエンド。デフォルトは `auto` |
| `--recreate` | 既存の仮想環境を削除して再作成 |
| `--help` | 使用方法を表示 |

既存環境の再作成が必要な場合に限り、以下を実行してください。

```sh
python setup_env.py --recreate
```

`--recreate` は既存仮想環境の内容を削除します。実行中の仮想環境やシンボリックリンクを経由した仮想環境の再作成は拒否します。仮想環境ではない既存ディレクトリも削除しません。

テスト専用スクリプトのオプションは `--venv PATH` と `--help` のみです。

### 手動で環境構築・テストを行う場合

スクリプトを使わず、uv コマンドを直接実行することもできます。新規環境の場合のみ `uv venv` を実行してください。

```sh
uv venv --python 3.13
uv pip install --torch-backend=auto -e ".[test]"
```

テストは別に実行します。

```sh
uv run --no-sync python -m unittest discover -s tests -v
```

`--torch-backend` は `uv pip` 系のコマンドに対応しており、通常の `uv sync` では使用できません。通常の `uv run` はプロジェクト同期により PyTorch を置き換える可能性があるため、手動でテストする場合は `--no-sync` を付けてください。仮想環境がなければ作成しない厳密なテスト実行には `run_tests.py` を使用してください。

### インストール結果と再現性

構築済みのデフォルト環境で PyTorch のバージョンとデバイスの利用可否を確認できます。

```sh
uv run --no-sync python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda, torch.cuda.is_available()); print('ROCm:', torch.version.hip); print('XPU:', torch.xpu.is_available())"
```

PyTorch の依存条件は 2.10 以降です。CUDA のバージョンは固定していません。過去のテスト環境は Python 3.13 / PyTorch 2.10.0 です。特定の版で再現する場合は、対応するインデックスにその版が存在することを確認し、新規環境で例えば次を実行してください。

```sh
uv pip install --torch-backend=auto -e ".[test]" "torch==2.10.0"
```

バックエンドによって配布されるビルドが異なるため、この環境構築方法では `uv.lock` の生成・更新は行いません。実験時は使用した PyTorch のバージョンとバックエンドを記録してください。

参考：[uv の PyTorch 連携ガイド](https://docs.astral.sh/uv/guides/integration/pytorch/#automatic-backend-selection)

## パフォーマンステスト

機能テスト（`run_tests.py`）とは独立した学習スループットの比較です。環境構築済みの状態で、リポジトリのルートから Windows / Linux 共通のコマンドを実行します。

```sh
python run_benchmark.py --output benchmark_results.json
```

仮想環境は `run_tests.py` と同じ規則（`--venv` > `UV_PROJECT_ENVIRONMENT` > `.venv`）で選択します。セットアップ、依存関係のインストール、同期は実行しません。GPU は利用可能な CUDA/ROCm、XPU の順に自動選択します。CPU のみで実行したい場合は `--device cpu` を指定してください（GPU 転送性能の評価にはなりません）。

### 比較条件

| モード | CPUプリフェッチ | Pinned Memory（GPU使用時） | デバイス転送 |
| --- | --- | --- | --- |
| `non_blocking`（基準） | あり | あり | 学習 Stream 上で `to(non_blocking=True)` |
| `device_prefetch` | あり | あり | Uploader Thread と専用 Stream で先行転送 |
| `blocking`（オプション） | あり | あり | `to(non_blocking=False)` |

標準 DataLoader に対しても複数ワーカー、CPU プリフェッチ、Pinned Memory を有効にし、非同期転送を使用する基準条件と比較します。同期転送との比較も追加する場合は `--include-blocking` を指定します。

### モデルとデータセット

MobileNet 風の小規模な CNN（通常の畳み込み、3段の Depthwise Separable Convolution、Global Average Pooling、全結合層）を使用します。Cross Entropy Loss と SGD（学習率 0.01、momentum 0.9）で Forward、Backward、パラメータ更新まで実行します。AMP は使用しません。

画像は RAM 上に事前生成した合成 RGB FP32 データ（128 枚の画像バンクを反復参照し、10 クラスの固定ラベルを付与）です。外部データセットのダウンロードや torchvision は不要です。各バッチは CPU DataLoader で通常どおり collate してから転送します。JPEG デコード・データ拡張・ディスク I/O の影響を抑えるための合成データであり、分類精度や実データセットでの学習速度を評価するものではありません。

### デフォルト設定

| パラメータ | デフォルト | CLI |
| --- | ---: | --- |
| 入力解像度 | 224×224 | `--image-size` |
| バッチサイズ | 32 | `--batch-size` |
| CPU ワーカー数 | 4 | `--workers` |
| CPU プリフェッチ数（ワーカーごと） | 2 | `--cpu-prefetch` |
| デバイスプリフェッチ枠数 | 4 | `--device-prefetch` |
| Persistent Workers | 有効（workers > 0） | — |
| Pinned Memory | 有効（GPU使用時） | `--no-pin-memory` で無効化 |
| ウォームアップ | 20 step | `--warmup-steps` |
| 計測 | 100 step | `--steps` |
| 繰り返し | 各条件3回 | `--repeats` |
| 画像バンクの枚数 | 128 | `--bank-size` |
| メインプロセスの PyTorch CPU スレッド数 | 2 | `--cpu-threads` |
| 乱数シード | 1234 | `--seed` |

1バッチの画像データ量は約18.375 MiB（ラベルを除く）です。Linux では多くのワーカー・先読み枠が /dev/shm の容量を消費します。共有メモリ不足やホストメモリ不足が発生する場合は、ワーカー数、先読み数、画像サイズ、画像バンクの枚数を減らしてください。

### 実行例

```sh
# CUDA を明示して比較（同期転送条件も追加）
python run_benchmark.py --device cuda:0 --include-blocking --output benchmark_results.json

# ワーカー数とデバイス先読み数を変更して計測
python run_benchmark.py --workers 8 --cpu-prefetch 3 --device-prefetch 8 --steps 300 --repeats 5 --output benchmark_w8_p8.json

# XPU 用の構築済み環境を指定
python run_benchmark.py --venv .venv-xpu --device xpu:0

# CPU で短時間の動作確認
python run_benchmark.py --device cpu --workers 2 --image-size 32 --batch-size 2 --warmup-steps 2 --steps 4 --repeats 2
```

### 測定方法と出力

各試行でモデルと optimizer を初期化し直し、同じ乱数シードと同じデータ順序を使います。CPU DataLoader は共通で、ワーカーを再利用します。試行の実行順は反復ごとに反転させます。

ウォームアップ後に現在の演算 Stream を同期し、所定ステップの学習を計測します。最後に演算 Stream を同期して、必要なデータ転送と学習演算の完了を待った時刻までを含めます。各ステップでの同期や loss.item() は行わず、ワーカー起動、モデル生成、ウォームアップ、エポック終端処理を計測区間から除外します。

出力項目：

- `ms_per_step`：計測区間の実時間 / ステップ数
- `images_per_s`：画像処理スループット
- `host_next_mean_ms` / `host_next_p95_ms`：CPU スレッドから見たバッチ取得時間の平均 / 95 パーセンタイル
- `host_copy_submit_mean_ms`：基準条件での CPU 側転送呼び出し時間（JSON に記録）
- `speedup_vs_non_blocking`：基準条件の試行時間中央値 / 比較条件の試行時間中央値
- `time_reduction_pct`：基準条件に対する処理時間の短縮率（負の場合は遅延）

条件ごとの試行時間の中央値、最小値、最大値とスループットをまとめます。`--output PATH` を指定すると、実行設定、デバイス、全試行の計測値および集計結果を JSON に保存します。

CPU 側のバッチ取得時間は GPU のアイドル時間や DMA 転送時間を直接表すものではありません。実際の転送と演算の重複は PyTorch Profiler や Nsight Systems 等で別途観測してください。CPU 側のデータ供給がボトルネックになっていないことは保証されないため、必要に応じてワーカー数を変更して比較してください。
