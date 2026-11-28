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

`run_benchmark.py` は構築済みの環境で測定を実行します。環境の選択規則は機能テストと共通です。以下はリポジトリ直下にある CUDA 環境での例です。ROCm は `--device cuda:0`、XPU は `--device xpu:0` で指定できます。

```sh
# 各段階のスループット。ウォームアップ後の500バッチを各条件5回測定
python run_benchmark.py --venv .venv-cuda --model resnet34 --stages A B C D E --include-blocking --warmup-batches 50 --batches 500 --repeats 5 --output benchmark-results/stages.json

# CPU ロードを取り除いた D で転送と学習を診断
python run_benchmark.py --venv .venv-cuda --stages D --profile --warmup-batches 50 --batches 500 --repeats 3 --output benchmark-results/pinned_profile.json

# W8/P4 の取得遅延を時系列で調べる
python run_benchmark.py --venv .venv-cuda --stages E --modes non_blocking on_demand threaded --workers 8 --cpu-prefetch 4 --profile --batches 500 --output benchmark-results/w8p4_profile.json
```

### 段階と転送方式

| 段階 | タイマーに含める処理 | 比較できること |
| --- | --- | --- |
| A `cpu_loader` | 標準 DataLoader のバッチ取得。GPU 環境の既定値ではピン留めまで | モデルやデバイス転送を待たずに CPU 側が供給できるバッチ数 |
| B `to`, `copy_` | 事前にピン留めした画像とラベルを同一 Stream 上で非同期転送 | 毎回の `Tensor.to()` と事前確保した宛先への `copy_()` の実効帯域。GiB/s は画像＋ラベルの総バイト数を最終転送完了までの実時間で割った値 |
| C `gpu_resident` | GPU に常駐するバッチを順に使って学習 | ホストからの転送を除いた学習スループット |
| D | 事前にピン留めしたバッチの転送と学習 | ワーカー、collate、Pin Memory Thread を通さず、転送方式だけを変更した効果 |
| E（既定） | 標準 DataLoader からの供給、転送、学習 | パイプライン全体のスループット |

D と E のうち、`blocking` は学習 Stream 上で同期転送、`non_blocking` は同じ Stream 上で非同期転送します。`on_demand` は学習スレッドでバッチ i の転送完了 Event への依存を設定し、専用 Stream に i+1 の転送を発行してから i を返します。E のこの方式では i+1 の CPU バッチ取得も学習スレッドが担います。`threaded` は既存の DevicePrefetchDataLoader（旧出力名 `device_prefetch`）を使用します。D は既定で全4方式、E は `blocking` を除く3方式です。`--include-blocking` で E に同期転送を追加し、`--modes` で D/E の比較対象を選択できます。

B の事前確保バッファは転送単体の試験専用です。学習を行う方式では各バッチの Tensor を保持でき、Forward / Backward 中に別のバッチで上書きすることはありません。

### 測定条件

既定の `--dataset synthetic` では合成 RGB FP32 画像と固定ラベルを順番に使います。A/E は各サンプルを DataLoader で collate し、B/D は計測前に同じバッチ列をピン留めし、C は同じバッチ列をデバイスに配置します。`--resident-batches N` はこの共通のバッチ周期を最大 N 個に制限します。画像数がバッチサイズで割り切れないとき、完全な周期は `画像数 / gcd(画像数, バッチサイズ)` バッチになるため、常駐メモリを抑えたいときは上限を指定してください。既定値では128枚を32枚ずつ、4バッチで循環します。

`--model` で `resnet18`、`resnet34`（既定）、`resnet50` を選択できます。最終層の出力数はデータセットのクラス数に合わせます。各試行で同じシードからモデルと optimizer を初期化し、Cross Entropy Loss と SGD（学習率 0.01、momentum 0.9）で Forward、Backward、パラメータ更新まで実行します。各段階の中で試行ごとに比較順を反転します。

| 設定 | 既定値 | CLI |
| --- | ---: | --- |
| 画像解像度・バッチサイズ | 224 × 224、32 | `--image-size`、`--batch-size` |
| 画像バンク枚数 | 128 | `--bank-size` |
| CPU ワーカー数・ワーカーあたりの先読み数 | 4、2 | `--workers`、`--cpu-prefetch` |
| THREADED のデバイス先読み枠数 | 4 | `--device-prefetch` |
| ウォームアップ・測定バッチ数 | 20、100 | `--warmup-batches`、`--batches` |
| 試行回数 | 3 | `--repeats` |
| メインプロセスの CPU スレッド数・シード | 2、1234 | `--cpu-threads`、`--seed` |

A/E はワーカー数が正なら persistent workers と spawn を使います。`--no-pin-memory` は A/E の CPU DataLoader に適用されます。B/D の GPU 測定では常にピン留めします。`--device cpu` は全段階の動作確認に使えます。この場合は GPU 転送帯域・Event 時間・GPU メモリ量を出力しません。既定の画像データは約18.375 MiB/バッチです。Linux のマルチワーカーで共有メモリが足りない場合は、ワーカー数や先読み枠数を減らしてください。

### Flowers の実画像でワーカー数を比較する

`--dataset flowers` の既定の配置先は `benchmark_dataset/flower_photos/` で、その直下の `daisy`、`dandelion`、`roses`、`sunflowers`、`tulips` をクラスとします。別の配置先は `--flowers-root PATH` で指定します。

A/E では各サンプルの取得時に JPEG を開き、RGB へデコードし、バイリニア補間で指定サイズの正方形にリサイズして、0〜1 の FP32 に変換します。5クラス分類のモデルを使い、画像順は試行ごとに同じシードで固定します。全画像を一巡すると先頭に戻り、再度デコードします。OS のファイルキャッシュは通常どおり有効です。

Flowers 用の追加依存は、測定前に対象環境に一度インストールします。以下は Windows の PowerShell での例です。Linux では仮想環境内の Python を `.venv-cuda/bin/python` と指定します。

```powershell
uv pip install --python .venv-cuda/Scripts/python.exe --torch-backend=auto -e ".[flowers]"

foreach ($workers in 0, 4, 8) {
    python run_benchmark.py --venv .venv-cuda --device cuda:0 --dataset flowers --stages E --modes non_blocking threaded --workers $workers --warmup-batches 32 --batches 240 --repeats 4 --output "benchmark-results/flowers-w$workers.json"
}
```

### Flowers のバッチを事前に用意して並列転送を測る

段階 D は、同じ順序の画像とラベルを計測前にすべてバッチ化し、ピン留めした CPU メモリから繰り返し読み出します。標準方式は学習 Stream 上で非同期転送を行い、THREADED は専用 Stream 上で先行転送します。段階 C は同じバッチを GPU に置いた状態で学習します。どちらも測定区間内で JPEG 読み込みやワーカー起動は発生しません。B/C/D を含む Flowers 測定では、既定で最大8バッチを用意します。`--resident-batches` で変更でき、同時に指定した A/E にも同じ画像周期を適用します。

以下は3モデルの速度を順番に測る PowerShell の実行例です。

```powershell
foreach ($model in 'resnet18', 'resnet34', 'resnet50') {
    python run_benchmark.py --venv .venv-cuda --device cuda:0 --model $model --dataset flowers --stages D C --modes non_blocking threaded --workers 0 --resident-batches 8 --warmup-batches 32 --batches 96 --repeats 6 --output "benchmark-results/resnet-comparison/$model.json"
}
```

#### ResNet-18・34・50 の測定結果（2026-11-28）

Windows 11、NVIDIA GeForce RTX 5060 Laptop GPU、PyTorch 2.15.0+cu132（CUDA 13.2）で測定しました。Flowers の同じ256枚を 224×224 の RGB FP32 に変換し、32枚ずつ8バッチで循環させました。デバイス先読みは4バッチです。各試行は32バッチでウォームアップした後、続く96バッチの Forward・Backward・SGD 更新を測定しました。プロファイルは無効で、標準とプリフェッチの実行順は試行ごとに反転しています。

**この表の1バッチは画像32枚です。** 画像テンソルの形状は `[32, 3, 224, 224]`（枚数、RGB チャネル、高さ、幅）、型は FP32 です。画像だけで 18.375 MiB、これに正解ラベル32個（int64、計256バイト）が加わります。

各方式の列は1バッチあたりの処理時間 **ms/batch** と、括弧内にスループット（枚/秒）を示します。いずれも6試行の中央値です。短縮率は標準方式の1バッチあたりの処理時間を基準としています。

| モデル | 標準の非同期転送（D） | DevicePrefetchDataLoader（D） | GPU 常駐（C） | 短縮時間（ms/batch） | 短縮率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ResNet-18 | 47.855（668.7） | 46.434（689.1） | 46.353（690.3） | 1.421 ms | 2.97% |
| ResNet-34 | 80.061（399.7） | 78.648（406.9） | 78.471（407.8） | 1.413 ms | 1.76% |
| ResNet-50 | 146.661（218.2） | 145.223（220.4） | 145.201（220.4） | 1.438 ms | 0.98% |

3モデルとも6試行すべてでプリフェッチが高速でした。入力サイズと転送量は共通で、短縮時間はどのモデルでも約1.4 ms/batch です。学習時間が長い ResNet-50 では相対的な短縮率が小さくなりました。この測定は CPU バッチが準備済みの条件で、JPEG デコードやバッチ生成の待ち時間は含みません。

#### 転送区間のプロファイル

転送と演算の重なりを診断する場合は、別の出力ファイルに記録します。

```sh
python run_benchmark.py --venv .venv-cuda --device cuda:0 --model resnet34 --dataset flowers --stages D --modes non_blocking threaded --workers 0 --resident-batches 8 --warmup-batches 32 --batches 96 --repeats 2 --profile --output benchmark-results/resnet34-profile.json
```

以前に同じ環境で実施した ResNet-34 のプロファイル2試行では、測定対象の転送 Event 時間が学習 Event 区間と重なる割合は標準方式で 0%、THREADED で 100% でした。THREADED のキュー空観測率は両試行とも 0% です。

### JSON の読み方

`--output PATH` は設定、段階・方式別の集計（`summary[段階][方式]`）、試行（`trials`）を JSON に保存します（`schema_version=2`）。通常の速度比較には `profiled=false` の試行を使います。`ms_per_step` はウォームアップ後から最終 Stream 同期までの実時間を測定バッチ数で割った値です。起動とエポック終了処理は計測外です。測定開始時は学習 Stream を同期し、先読み済みのバッチは引き継ぎます。実効速度は段階内の試行中央値で比較します。

`iterations` は測定バッチ順の時系列です。既存の JSON キー `step` は測定開始からのバッチ番号、`data_id` はウォームアップを含むバッチ番号です。どちらも 0 から数えます。`host_next_ms` は利用側の `next()`、`host_iteration_ms` はバッチ要求からそのバッチの CPU 処理・命令発行終了までの実時間です。GPU の非同期処理はその後も続きます。`statistics` は各指標の平均・中央値・母標準偏差・P95・P99 を持ちます。パーセンタイルには nearest-rank 法を使います。

#### `--profile` で追加する指標

転送と学習を両方測る試行の `upload_compute_overlap_pct` は、転送 Event 区間のうち、いずれかのバッチの学習 Event 区間と重なった時間の割合です。先頭の測定バッチの学習開始から最後の学習終了までを対象にし、その外に先読みされた転送は分母から除きます。対象区間内に転送がない場合は `null` です。

| 指標 | 読み方 |
| --- | --- |
| `cpu_load_ms` | THREADED の Uploader または ON_DEMAND の学習スレッドで、元のバッチの `next()` に費やした時間。D では準備済みバッチの取得時間 |
| `upload_submit_ms` / `upload_gpu_ms` | CPU の転送 API 呼び出し時間 / 転送 Stream 上で画像とラベルの転送を挟んだ Event 間隔。同期コピーの CPU 時間には待機も含む |
| `free_slot_wait_ms` / `ready_slot_wait_ms` | THREADED の空きスロット待ち / 利用側のキュー取得にかかった時間 |
| `ready_queue_size` / `queue_empty_rate` | THREADED の要求直前に観測した、転送命令発行済みの未取得バッチ数（終端通知を除く） / 空なら1、その他は0。試行全体の平均が空キュー観測率 |
| `compute_gpu_ms` / `compute_gap_gpu_ms` | 学習 Stream 上で学習処理を挟んだ Event 間隔 / 直前の測定バッチの学習終了から今回の学習開始までの間隔 |
| `upload_start_ms`, `upload_end_ms`, `compute_start_ms`, `compute_end_ms` | 試行共通の GPU Event を原点とする時刻。前後のバッチを含めて転送区間と学習区間の重なりを追跡できる |
| `peak_allocated_memory` / `peak_reserved_memory` | ウォームアップ直後にピーク統計をリセットして得た、試行単位の Tensor 確保量 / Allocator 予約量のピーク（バイト）。開始時に生存するモデルやバッチも含む |

キューの観測後、取得するまでに Uploader が新しいバッチを投入することがあります。キューに入る時点で発行済みの転送は、専用 Stream 上で実行待ちの場合があります。Event の経過時間は測定区間の同期後にまとめて読み取ります。学習 Stream の区間やその間の空白には、転送、他の Stream の活動、CPU からの命令待ちが含まれ得ます。GPU 全体のアイドル率や個々のカーネルの稼働時間を知るには、デバイストレースを参照してください。[PyTorch の Event API](https://docs.pytorch.org/docs/stable/generated/torch.Event.html)

### Windows / CUDA での測定例（旧モデル small_cnn）

以下は旧モデルの小規模 CNN を Windows 11、RTX 5060 Laptop GPU、PyTorch 2.15.0+cu132 で測定した記録です。下表は500バッチ・5試行、プロファイル無効時の ms/batch の試行中央値です。E は4ワーカー、CPU 先読み2、デバイス先読み4です。

| 段階 | BLOCKING | NON_BLOCKING | ON_DEMAND | THREADED |
| --- | ---: | ---: | ---: | ---: |
| D（ピン留め済みバッチ） | 5.666 | 5.380 | 4.053 | 4.052 |
| E（CPU DataLoader を含む） | 8.573 | 8.614 | 8.659 | 8.746 |

D の THREADED は NON_BLOCKING より24.7%短く、GPU 常駐の C（3.910 ms/batch）に近づきました。B の実効帯域は `to()`、事前確保した宛先への `copy_()` ともに13.33 GiB/s でした。A の CPU バッチ供給単体で7.603 ms/batch を要し、E では D で得られた時間短縮が現れませんでした。

別の診断では、8ワーカー、CPU 先読み4、ウォームアップ50バッチ、測定300バッチ × 3試行で D/E の `non_blocking on_demand threaded` を `--profile` 付きで測定しました。E の THREADED のキュー取得待ち P95 は31.27 ms、Uploader の CPU バッチ取得 P95 は46.40 ms、転送 Event 区間の P95 は1.44 ms でした（各試行の P95 の中央値）。キュー取得待ちが20 ms 以上だった110件すべてで、同じバッチの CPU 取得も20 ms 以上でした。今回の長い待ちは CPU バッチの供給段階まで絞れます。ワーカー、collate、ピン留めの内訳はこの測定範囲外です。

同じ300バッチ × 3試行でプロファイルを無効にすると、W8/P4 の E は NON_BLOCKING が8.576、THREADED が8.939 ms/batch でした。一方、この RAM 上の合成データを `--workers 0` で供給すると A は1.721 ms/batch になり、E の THREADED は3試行とも NON_BLOCKING より短くなりました。中央値は NON_BLOCKING が6.426、ON_DEMAND が5.774、THREADED が4.043 ms/batch です。ディスク読み込みや画像のデコードを行うデータセットでは、ワーカー数と CPU 供給時間の関係を改めて測定してください。
