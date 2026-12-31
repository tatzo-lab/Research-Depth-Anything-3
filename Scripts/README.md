# 実験コード

Depth Anything 3をGPUで推論し、奥行きと撮影位置の誤差、時間、メモリーを測定する。

## 環境構築

リポジトリの直下で実行する。GPUはCUDA 13.0に対応したものを使う。

```bash
git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
git -C Depth-Anything-3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
conda create -y -n da3 python=3.13
conda activate da3
cd Scripts
pip install -r requirements.txt
pip install -r requirements-api.txt   # APIとテスト
python download.py                    # 重み（679MB）とTUM RGB-Dの2つの動画（約1.8GB）
```

公開実装は、pipでインストールせずに`Depth-Anything-3/src`から読み込む。重みはHugging Faceのキャッシュに、動画は`exp/cache/`に入る。

## 実行

`Scripts/`で実行する。

```bash
python demo.py        # 自作した部屋の画像8枚から、奥行きと撮影位置を予測する
python real_data.py   # TUM RGB-Dで、入力方法、画像の枚数、モデルを変えて誤差を測定する
python benchmark.py   # 画像の枚数、解像度、数値形式を変えて、時間とピークメモリーを測定する
python -m pytest src/tests -q
```

| 記事第3部の節 | スクリプト |
|---|---|
| 動作実験 | `demo.py`、`real_data.py` |
| メモリー、推論速度 | `benchmark.py` |

`benchmark.py`は、条件ごとに子プロセスで測定する。GPUのメモリーが足りない条件は「メモリー不足」と記録し、次の条件に進む。

## 層の構成

```
schemas/   ← 何にも依存しない（common.py / experiment.py / contract.py）
dataset/   → schemas            部屋の画像の描画、TUM RGB-Dの取得と読み込み、画像の読み込み
model/     → schemas            重みの取得、モデルの構築、前処理、推論、3次元の点の計算
evaluation/→ 依存なし            撮影位置と奥行きの指標、時間とピークメモリーの測定
reporting/ → 依存なし            図と表
api/       → 上記すべて          FastAPIによるAPI
tests/     → 上記すべて
```

別のモデルに替えるときは、`model/`と`api/deps.py`の`build_pipeline()`を書き換える。

## API

```bash
python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8765
```

| エンドポイント | 層 | モデル |
|---|---|---|
| `GET /health` | なし | 使う |
| `POST /normalize` | `dataset` | 使わない |
| `POST /preprocess` | `model/preprocess` | 使わない |
| `POST /infer` | `model/pipeline` | 使う |
| `POST /visualize` | `reporting` | 使わない |

```bash
curl -s http://127.0.0.1:8765/health
# RGBのPNGに変換する。幅と高さはX-WidthとX-Heightのヘッダーに入る
curl -s -o rgb.png -F image=@photo1.jpg http://127.0.0.1:8765/normalize
# モデルに入力する大きさに変える
curl -s -o input.png -F image=@photo1.jpg "http://127.0.0.1:8765/preprocess?process_res=504"
# 同じ場所の画像を渡すと、撮影の向きと位置、14画素ごとの奥行きを出力する
curl -s -F images=@photo1.jpg -F images=@photo2.jpg http://127.0.0.1:8765/infer
# 16ビットのPNGの奥行きに色を付ける
curl -s -o color.png -F depth=@depth.png http://127.0.0.1:8765/visualize
```

## 入力と出力

- 入力は、スクリプトで描画する部屋の画像と、`download.py`で取得するTUM RGB-D。`data/`は置かない。
- `exp/`はスクリプトの出力先。生成物なのでコミットしない。記事の図は`docs/images/`に置く。

## ライセンス

| 対象 | ライセンス |
|---|---|
| 公開実装（[ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3)） | Apache-2.0 |
| 重み（[DA3-SMALL](https://huggingface.co/depth-anything/DA3-SMALL)、[DA3-BASE](https://huggingface.co/depth-anything/DA3-BASE)） | Apache-2.0 |
| [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset)（Sturm、Engelhard、Endres、Burgard、Cremers） | CC BY 4.0 |

記事は[docs/DepthAnything3.md](../docs/DepthAnything3.md)にある。
