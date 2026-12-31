# Research-Depth-Anything-3

- 背景・課題：画像から3次元の点群を作るCOLMAPは、室内を撮影したScanNet++で、点群の精度が100点満点の15.7です。1回の推論で求めるVGGTは、2つのTransformerを重ね、奥行きや3次元の点などを別々に予測します。
- 手法・結果：1つのTransformerで、写っている物までの距離と方向を画素ごとに予測し、3次元の点群を作ります。DA3-Giantは、VGGTより点群の精度が平均23.6%高くなりました。
- 読者対象：メモリー16GBのGPUで、数十枚の画像から、3次元の点群を作りたい方向けです。

- [調査ドキュメント](docs/DepthAnything3.md)

## ライセンス

| 対象 | ライセンス |
|---|---|
| コード | [Apache-2.0](LICENSE)。公開実装を参考にした部分の表示は[NOTICE](NOTICE) |
| `docs/images/office_depth.png`、`docs/images/point_clouds.png` | TUM RGB-D（Sturm、Engelhard、Endres、Burgard、Cremers、CC BY 4.0）を加工して作成 |
| そのほかの`docs/images/`の画像 | 自作した部屋の画像と、Depth Anything 3（Apache-2.0）の出力、測定結果のグラフ |

重みとデータの取得元は[Scripts/README.md](Scripts/README.md)にあります。
