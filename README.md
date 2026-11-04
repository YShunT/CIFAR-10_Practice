# CIFAR-10 画像分類 API

CIFAR-10 データセット（32×32 のカラー画像 60,000 枚）を使い、画像を 10 クラス（airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck）に分類する CNN を学習し、その推論結果を返す Web API を作る。

## 構成

```
.
├── data/        # データ（git管理外）
├── src/         # 学習・評価コード（詳細は src/README.md）
├── api/         # 推論 API（実装予定）
└── outputs/     # 実行結果（実験ごとのログ・図・metrics・学習済みモデル）
```

## 実行方法

1. [CIFAR-10 公式サイト](https://www.cs.toronto.edu/~kriz/cifar.html) から `cifar-10-python.tar.gz`（CIFAR-10 python version）をダウンロードし、展開せずに `data/` に置く
2. 実行する

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python src/main.py
```

結果は `outputs/<実験名>/` に保存される（実験名は `src/config.py` の `OUTPUT_DIR` で指定）。

| ファイル | 内容 |
|---|---|
| `.log` | 学習ログ（エポックごとの loss・accuracy、test の classification report） |
| `config.json` | 実験条件 |
| `metrics.json` | best エポックでの valid / test の accuracy・macro F1・logloss |
| `learning_curve.png` | train / valid の error・logloss の推移 |
| `confusion_matrix_test.png` | test の混同行列（行ごとに正規化） |
| `model.pt` | 学習済みモデルの重み（API で読み込む） |

動作確認環境：macOS 26.4.1 / Apple M5（MPS）/ メモリ 32GB / Python 3.11.15 / torch 2.15.0 / torchvision 0.29.2 / scikit-learn 1.9.1 / numpy 2.4.6 / matplotlib 3.11.2

## 検証方法

- 公式の学習データ 50,000 枚を train 45,000 枚 / valid 5,000 枚に層化分割（seed=42 で固定）
- test は公式のテストデータ 10,000 枚
- エポックごとに valid で評価し、valid accuracy が最も高いエポックのモデルを採用する
- test は最後に 1 回だけ評価する
- 主指標は accuracy、副指標は macro F1

## 学習条件

基本の条件（CNN_final で変えた点は下の表を参照）。前処理・最適化・バッチサイズは [PyTorch の CIFAR-10 チュートリアル](https://pytorch.org/tutorials/beginner/blitz/cifar10_tutorial.html) と同じ。

- 前処理：`ToTensor` で [0, 1] にした後、`Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))` で [-1, 1] に正規化
- 損失関数：CrossEntropyLoss
- 最適化：SGD（lr=0.001, momentum=0.9）
- バッチサイズ 4、20 エポック

実験ごとの変更点（前の実験との差分を 1 つずつ加える）：

| 実験 | 変更点 |
|---|---|
| BASELINE | チュートリアルのモデル（Conv 5×5 × 2 + 全結合 × 3） |
| CNN_plus_param | モデルの幅と深さを増やす（Conv 3×3 × 2 + MaxPool のブロック × 3、16/32/64ch） |
| CNN_param_aug | 学習データのみデータ拡張（`RandomCrop(32, padding=4)` + `RandomHorizontalFlip`） |
| CNN_final | 各 Conv の後に BatchNorm を追加。バッチサイズを 32 にし、学習率をそれに合わせて 8 倍の 0.008 にする。40 エポックに延長し、学習率を `CosineAnnealingLR` で 0.008 → 0 へ下げる |

## 推論 API（実装予定）

- request: 画像データ、または保存先ストレージの URI
- response: 与えられた画像の分類結果とその予測スコア

```json
{
  "predictions": [
    {
      "classification_results": ["cat"],
      "score": [0.8342]
    }
  ]
}
```

## 結果

| 実験 | モデル | パラメータ数 | valid accuracy | test accuracy | test macro F1 |
|---|---|---|---|---|---|
| BASELINE | CNN（Conv 5×5 × 2 + 全結合 × 3） | 62,006 | 0.6372 | 0.6305 | 0.6320 |
| CNN_plus_param | CNN（Conv 3×3 × 2 + MaxPool のブロック × 3（16/32/64ch）+ 全結合 × 3） | 206,094 | 0.7460 | 0.7390 | 0.7377 |
| CNN_param_aug | + データ拡張（ランダムクロップ + 左右反転） | 206,094 | 0.7950 | 0.7857 | 0.7847 |
| CNN_final | + BatchNorm | 206,318 | 0.8690 | 0.8627 | 0.8625 |