# CIFAR-10 画像分類 API

CIFAR-10 の画像を 10 クラス（airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck）に分類する CNN を学習し、推論結果を返す Web API を作る。

## 構成

```
.
├── src/         # 学習・評価コード
├── api/         # 推論 API
├── outputs/     # 実験ごとのログ・図・metrics・学習済みモデル
└── data/        # データ（git 管理外）
```

動作確認環境：macOS 26.4.1 / Apple M5（MPS）/ Python 3.11.15 / torch 2.15.0 / torchvision 0.29.2 / fastapi 0.162.0（その他は `requirements.txt`）

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 学習

[CIFAR-10 公式サイト](https://www.cs.toronto.edu/~kriz/cifar.html) から `cifar-10-python.tar.gz` をダウンロードし、展開せずに `data/` に置いて実行する。結果は `outputs/<実験名>/` に保存される（実験名は `src/config.py` の `OUTPUT_DIR`）。

```bash
python src/main.py
```

- train 45,000 枚 / valid 5,000 枚に層化分割し、test は公式の 10,000 枚
- valid accuracy が最も高いエポックのモデルを採用し、test は最後に 1 回だけ評価する

| 実験 | 変更点 |
|---|---|
| BASELINE | PyTorch チュートリアルのモデル（Conv 5×5 × 2 + 全結合 × 3）。SGD（lr=0.001）、バッチサイズ 4、20 エポック |
| CNN_plus_param | モデルの幅と深さを増やす（Conv 3×3 × 2 + MaxPool のブロック × 3、16/32/64ch） |
| CNN_param_aug | データ拡張（ランダムクロップ + 左右反転） |
| CNN_final | BatchNorm を追加。バッチサイズ 32・lr=0.008、40 エポック、CosineAnnealingLR |

## 結果

| 実験 | パラメータ数 | valid accuracy | test accuracy | test macro F1 |
|---|---|---|---|---|
| BASELINE | 62,006 | 0.6372 | 0.6305 | 0.6320 |
| CNN_plus_param | 206,094 | 0.7460 | 0.7390 | 0.7377 |
| CNN_param_aug | 206,094 | 0.7950 | 0.7857 | 0.7847 |
| CNN_final | 206,318 | 0.8690 | 0.8627 | 0.8625 |