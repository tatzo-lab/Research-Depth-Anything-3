# 画像から3次元の点群を作るDepth Anything 3

## 論文概要

| 項目 | 内容 |
|---|---|
| 論文 | Depth Anything 3: Recovering the Visual Space from Any Views |
| 著者所属 | ByteDance Seed、Zhejiang University、ByteDance Intelligent Creation |
| 学会 | ICLR 2026（口頭発表） |
| リンク | https://arxiv.org/abs/2511.10647 |

Depth Anything 3（DA3）は、同じ場所を撮影した画像から、画素ごとの奥行きを予測し、3次元の点群を作るモデルです。点群は、写っている物の表面を点の集まりで表したデータです。

商用利用できるDA3-SMALLとDA3-BASEを、メモリー16GBのT4 GPUで動かしました。

## 3行まとめ

- **背景と課題：** 画像から3次元の点群を作るCOLMAPは、室内を撮影したScanNet++で、点群の精度が100点満点の15.7です。1回の推論で求めるVGGTは、2つのTransformerを重ね、奥行きや3次元の点などを別々に予測します。
- **提案手法と成果：** 1つのTransformerで、写っている物までの距離と方向を画素ごとに予測し、3次元の点群を作ります。DA3-Giantは、VGGTより点群の精度が平均23.6%高くなりました。
- **対象読者：** メモリー16GBのGPUで、数十枚の画像から、3次元の点群を作りたい方向けです。

## 第1部：落合フォーマット

### 技術名

Depth Anything 3です。2025年11月にarXivで公開された、ICLR 2026の採択論文です。1枚の画像、同じ場所を撮影した画像の組、動画から、3次元の点群を作るモデルです。

### 何がすごいのか

画像から点群を作るには、画像どうしで同じ点を探し、どこから撮影したかを計算し、最後に奥行きを求めるのが一般的です。DA3は、これらを1回の推論で行います。必要な入力は画像です。

| 項目 | COLMAP | VGGT | DA3-Giant |
|---|---|---|---|
| 求め方 | 点の対応付け、撮影位置、奥行きの順に計算 | 1回の推論 | 1回の推論 |
| 撮影位置と向きの精度（Auc3） | 13.3 | 62.6 | 83.2 |
| 点群の精度（F1） | 15.7 | 66.4 | 76.4 |
| 推論速度（A100、32枚） | 記載なし | 1秒に34.1枚 | 1秒に37.6枚 |

精度は、室内を撮影したScanNet++の値です。Auc3は、画像のペアごとに求めた向きと位置の誤差を、3度までの範囲で集計した値です。F1は、点群の適合率と再現率をまとめた値です。どちらも100が満点です。

### 技術のキモ

画素ごとに、奥行きと光線を予測します。奥行きは写っている物までの距離、光線は撮影位置と方向を表す6つの数値です。2つを組み合わせると、画像ごとの距離を1つの空間に重ねられます。

画像の間の対応は、事前学習済みのTransformerのAttentionで調べます。途中の層から、全画像のトークンをまとめてAttentionに入力します。

### 何に使えるのか

ロボットや複合現実で、撮影した画像から周囲の点群を作る処理に使えます。追加で学習すると、撮影していない視点の画像も作れます。

## 第2部：論文解説

### 背景

奥行きの推定、撮影位置の推定、3次元の復元は、タスクごとに専用のモデルが作られてきました。VGGTは1つのモデルにまとめましたが、3分の2のブロックは事前学習なしで学習を始めます。

### 目的

点群を作るために最小限必要な予測対象を調べ、1つの標準的なTransformerで予測することです。

### 既存技術

| 手法 | 特徴 |
|---|---|
| COLMAP、GLOMAP | 画像の特徴点を対応付け、撮影位置と奥行きを順に計算する |
| DUSt3R | 2枚の画像から、画素ごとの3次元の点を直接予測する |
| VGGT | 2つのTransformerを重ね、撮影位置、奥行き、3次元の点を予測する |
| Depth Anything 2 | 1枚の画像から奥行きを予測する |

### 提案技術

従来のモデルが予測していた3次元の点を、奥行きと光線に替えました。撮影の向きを表す回転行列は、直交する条件を満たす必要があります。光線は画素ごとの数値なので、奥行きと同じように予測できます。

```mermaid
flowchart LR
  I["画像<br/>1枚から多数"] --> A["画像ごとの<br/>Attention<br/>（全体の3分の2の層）"]
  C["撮影位置<br/>（分かる場合）"] -.-> A
  A --> B["画像をまたぐAttentionと<br/>画像ごとのAttentionを交互<br/>（残り3分の1の層）"]
  B --> D["奥行き"]
  B --> R["光線"]
  B --> P["撮影の向きと位置"]
  D --> X["3次元の点群"]
  R --> X
```

モデルは、DINOv2で事前学習したTransformerです。構造はDINOv2のままです。画像をまたぐAttentionは、トークンの並べ替えで計算します。画像が1枚のときは、通常の奥行き推定と同じ計算です。

撮影の向きと位置は、光線からも計算できます。推論を速くするため、直接出力する小さなヘッドも加えています。

実写のデータの奥行きには、雑音や欠けがあります。合成データで学習した教師モデルで細かい奥行きを予測し、実写の奥行きの縮尺に合わせて、学習の正解にします。

```mermaid
flowchart LR
  S["合成データ"] --> T["教師モデル<br/>1枚から奥行きを予測"]
  V["実写の画像"] --> T
  T --> L["細かい奥行き"]
  G["実写の奥行き<br/>雑音や欠けがある"] --> M["縮尺を合わせる"]
  L --> M
  M --> D["DA3の学習の正解"]
```

### 実験

5つのデータセットで、撮影位置と向き、点群の精度を評価しています。DA3-Giantは、VGGTより撮影位置と向きの精度が平均35.7%、点群の精度が平均23.6%高くなりました。

次の表は、画像を入力した結果です。

| モデル | HiRoomのAuc3 | HiRoomのF1 | ScanNet++のAuc3 | ScanNet++のF1 |
|---|---|---|---|---|
| COLMAP | 13.0 | 16.8 | 13.3 | 15.7 |
| VGGT | 49.1 | 56.7 | 62.6 | 66.4 |
| DA3-Giant | 81.7 | 89.3 | 83.2 | 76.4 |
| DA3-Base | 12.8 | 18.6 | 16.2 | 39.7 |
| DA3-Small | 3.40 | 12.9 | 2.86 | 24.2 |

1枚の画像の奥行き推定では、KITTIで、正解との比が1.25倍以内の画素が95.3%です。Depth Anything 2は94.6%でした。

Ablationでは、次の3つを変えると精度が下がりました。

| 変えた点 | 評価 | 変える前 | 変えた後 |
|---|---|---|---|
| 光線の代わりに、撮影の向きと位置を直接予測 | 5データの平均のAuc3 | 36.0 | 14.1 |
| 1つのTransformerを、VGGTと同じ2つの構造に変更 | ScanNet++のAuc3 | 30.3 | 2.03 |
| 教師モデルの奥行きを使わずに学習 | HiRoomのAuc3 | 39.2 | 11.2 |

## 第3部：動かしてみた

公開実装と、DA3-SMALL、DA3-BASEの重み（すべてApache-2.0）をT4 GPUで動かしました。

### 環境構築と実装

| 項目 | 内容 |
|---|---|
| GPU | Tesla T4（15,360MiB）、ドライバー580.82.07、CUDA 13.0 |
| CPUとメモリー | Intel Xeon 2.00GHzの2コア、12GB |
| OSとPython | Ubuntu 24.04.5 LTS、Python 3.13.18 |
| 主なライブラリ | PyTorch 2.14.1、torchvision 0.29.1、numpy 2.4.6、OpenCV 4.14.0 |

```bash
# このリポジトリを取得し、その直下に公開実装を置く
git clone https://github.com/tatzo-lab/Research-Depth-Anything-3.git
cd Research-Depth-Anything-3
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
git -C Depth-Anything-3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
# Python 3.13の環境を作り、依存パッケージを入れる
# 公開実装は、pipでインストールせずにフォルダーから読み込む
conda create -y -n da3 python=3.13
conda activate da3
cd Scripts
pip install -r requirements.txt
# 学習済みの重み（679MB）と、TUM RGB-Dの2つの動画（約1.8GB）を取得する
python download.py
```

`inference()` に画像のリストを渡すと、画素ごとの奥行きと、画像ごとの撮影の向きと位置を出力します。

```python
import sys

import numpy as np
import torch

sys.path.insert(0, "../Depth-Anything-3/src")
from depth_anything_3.api import DepthAnything3

from src.dataset import load_views
from src.evaluation import depth_errors, pose_errors


def to_world_points(depth, extrinsic, intrinsic):
    """画素ごとに、撮影位置 + 奥行き × 光線の向きを計算する。"""
    height, width = depth.shape
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    pixels = np.stack([u, v, np.ones_like(u)], -1)
    rotation, shift = extrinsic[:3, :3], extrinsic[:3, 3]
    rays = pixels @ np.linalg.inv(intrinsic).T @ rotation
    return -rotation.T @ shift + depth[..., None] * rays


# 公開実装は、is_bf16_supported()がTrueのときbfloat16で計算する
# T4はbfloat16の演算に対応していないが、既定の判定はTrueになる
# GPUが対応している場合だけTrueにして、T4ではfloat16で計算する
native = torch.cuda.is_bf16_supported(including_emulation=False)
torch.cuda.is_bf16_supported = lambda *args, **kwargs: native

# 机の周りを撮影した動画から、同じ間隔で16枚を選ぶ
views = load_views("office", 16)
model = DepthAnything3.from_pretrained("depth-anything/DA3-BASE").to("cuda")
result = model.inference(views.images, process_res=504)

points = [to_world_points(*v) for v in zip(result.depth, result.extrinsics, result.intrinsics)]
print("奥行き", result.depth.shape, "カメラ", result.extrinsics.shape)
print("3次元の点", np.stack(points).shape)
print(f"奥行きの誤差 {100 * depth_errors(result.depth, views.depth)['abs_rel']:.1f}%")
print(f"位置の誤差 {pose_errors(result.extrinsics, views.extrinsics)['position_cm']:.1f}cm")
# 奥行き (16, 378, 504) カメラ (16, 3, 4)
# 3次元の点 (16, 378, 504, 3)
# 奥行きの誤差 4.6%
# 位置の誤差 7.5cm
```

### 動作実験

机、箱、球を置いた部屋の画像を自作し、DA3-BASEに8枚を入力しました。奥行きの誤差は0.9%、撮影位置の誤差は1.7cmです。

![自作した部屋の画像と、奥行きの正解と予測](images/demo_depth.png)

次に、室内を撮影したTUM RGB-D（CC BY 4.0）の2つの動画で、精度を測定しました。deskは机の上を約23秒、officeは机の周りを約87秒撮影しています。動画の最初から最後まで、同じ間隔で画像を選びました。

DA3の奥行きは縮尺が任意なので、全画像に共通の縮尺を1つ掛けてから正解と比べます。DA3-BASEで、16枚の画像の入力方法を変えました。

| 動画 | 入力 | 奥行きの誤差 | 1.25倍以内の画素 |
|---|---|---|---|
| desk | 1枚ずつ | 30.1% | 49.8% |
| desk | 16枚をまとめて | 4.1% | 98.1% |
| desk | 16枚とカメラの正解 | 4.1% | 98.0% |
| office | 1枚ずつ | 32.7% | 48.6% |
| office | 16枚をまとめて | 4.6% | 97.0% |
| office | 16枚とカメラの正解 | 4.2% | 97.4% |

1枚ずつ入力すると縮尺が画像ごとに変わり、まとめて入力すると全画像でそろいます。1.25倍以内の画素は、予測と正解の比が1.25倍以内の画素の割合です。

図は、officeの16枚のうち4枚です。灰色は、正解の値がない画素です。

![officeの画像と、奥行きの正解、1枚ずつの予測、16枚をまとめた予測](images/office_depth.png)

画像の枚数とモデルを変えた結果です。

| 動画 | 画像 | モデル | 向きの誤差 | 位置の誤差 | 奥行きの誤差 |
|---|---|---|---|---|---|
| desk | 8枚 | DA3-SMALL | 6.2度 | 5.6cm | 7.0% |
| desk | 8枚 | DA3-BASE | 2.7度 | 4.4cm | 5.0% |
| desk | 16枚 | DA3-SMALL | 5.9度 | 7.1cm | 6.5% |
| desk | 16枚 | DA3-BASE | 2.7度 | 3.5cm | 4.1% |
| desk | 32枚 | DA3-SMALL | 3.9度 | 5.8cm | 6.3% |
| desk | 32枚 | DA3-BASE | 2.2度 | 2.7cm | 3.6% |
| office | 8枚 | DA3-SMALL | 8.8度 | 34.2cm | 10.3% |
| office | 8枚 | DA3-BASE | 3.3度 | 17.4cm | 6.6% |
| office | 16枚 | DA3-SMALL | 3.9度 | 14.0cm | 7.1% |
| office | 16枚 | DA3-BASE | 3.8度 | 7.5cm | 4.6% |
| office | 32枚 | DA3-SMALL | 6.2度 | 13.4cm | 5.9% |
| office | 32枚 | DA3-BASE | 2.3度 | 5.8cm | 4.4% |

位置の誤差は、予測した撮影位置が正解からずれた距離です。全体の縮尺、向き、位置を正解に合わせてから計算しました。

DA3-BASEに32枚を入力し、奥行きと撮影位置から点群を作りました。真上から見た図で、赤い線がカメラの動きです。

![真上から見た点群とカメラの動き](images/point_clouds.png)

### メモリー

重みのファイルは、DA3-SMALLが137MB、DA3-BASEが542MBです。自作した部屋の画像を504×378に縮小し、枚数を変えて、GPUのピークメモリーを測定しました。

| 画像 | DA3-SMALL | DA3-BASE |
|---|---|---|
| 1枚 | 255MB | 747MB |
| 8枚 | 1,210MB | 2,296MB |
| 16枚 | 1,439MB | 2,708MB |
| 32枚 | 1,895MB | 3,521MB |
| 64枚 | 2,798MB | 5,155MB |
| 128枚 | 4,611MB | 8,432MB |

公開実装のままT4で動かすと、bfloat16で計算します。このときのAttentionは、トークン数の2乗に比例するメモリーが必要です。上の表はfloat16の値です。

| 画像と数値形式 | DA3-SMALLのメモリー | DA3-SMALLの時間 | DA3-BASEのメモリー | DA3-BASEの時間 |
|---|---|---|---|---|
| 8枚、bfloat16 | 3,472MB | 0.83秒 | 7,163MB | 2.01秒 |
| 8枚、float16 | 1,210MB | 0.41秒 | 2,296MB | 0.69秒 |
| 16枚、bfloat16 | 13,036MB | 2.56秒 | メモリー不足 | メモリー不足 |
| 16枚、float16 | 1,439MB | 0.85秒 | 2,708MB | 1.53秒 |

### 推論速度

図は、16枚を入力したときの4枚分の入力と、DA3-BASEが出力した奥行きです。

![測定に使った画像と、予測した奥行き](images/benchmark_io.png)

ウォームアップ1回のあとに3回測定した中央値です。画像の縮小から、奥行きと撮影位置の出力までの時間です。

| 画像 | DA3-SMALL | DA3-BASE |
|---|---|---|
| 1枚 | 0.07秒 | 0.11秒 |
| 8枚 | 0.41秒 | 0.69秒 |
| 16枚 | 0.85秒 | 1.53秒 |
| 32枚 | 1.82秒 | 3.62秒 |
| 64枚 | 4.96秒 | 10.15秒 |
| 128枚 | 15.71秒 | 31.67秒 |

![画像の枚数と、時間、ピークメモリー](images/scaling.png)

16枚の画像で、解像度を変えました。

| 解像度 | DA3-SMALLのメモリー | DA3-SMALLの時間 | DA3-BASEのメモリー | DA3-BASEの時間 |
|---|---|---|---|---|
| 252×196 | 477MB | 0.21秒 | 1,097MB | 0.42秒 |
| 378×280 | 866MB | 0.43秒 | 1,739MB | 0.83秒 |
| 504×378 | 1,439MB | 0.85秒 | 2,708MB | 1.53秒 |
| 630×476 | 2,180MB | 1.37秒 | 3,949MB | 2.75秒 |

## まとめ

- **背景と課題：** 画像から3次元の点群を作るCOLMAPは、室内を撮影したScanNet++で、点群の精度が100点満点の15.7です。1回の推論で求めるVGGTは、2つのTransformerを重ね、奥行きや3次元の点などを別々に予測します。
- **提案手法と成果：** 1つのTransformerで、写っている物までの距離と方向を画素ごとに予測し、3次元の点群を作ります。DA3-Giantは、VGGTより点群の精度が平均23.6%高くなりました。
- **対象読者：** メモリー16GBのGPUで、数十枚の画像から、3次元の点群を作りたい方向けです。

## 参考資料

- Lin et al., "Depth Anything 3: Recovering the Visual Space from Any Views", ICLR 2026, arXiv:2511.10647, 2025年11月, https://arxiv.org/abs/2511.10647
- 公式実装 ByteDance-Seed/Depth-Anything-3（Apache-2.0）, https://github.com/ByteDance-Seed/Depth-Anything-3
- 重み depth-anything/DA3-SMALL（Apache-2.0）, https://huggingface.co/depth-anything/DA3-SMALL
- 重み depth-anything/DA3-BASE（Apache-2.0）, https://huggingface.co/depth-anything/DA3-BASE
- プロジェクトページ, https://depth-anything-3.github.io
- Sturm, Engelhard, Endres, Burgard, Cremers, "A Benchmark for the Evaluation of RGB-D SLAM Systems", IROS 2012, TUM RGB-D（CC BY 4.0、2つの図に加工して使用）, https://cvg.cit.tum.de/data/datasets/rgbd-dataset
- Wang et al., "VGGT: Visual Geometry Grounded Transformer", CVPR 2025, https://arxiv.org/abs/2503.11651
