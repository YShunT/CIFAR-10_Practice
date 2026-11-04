```
src/
├── config.py    # パス・クラス名・乱数シード・学習パラメータ
├── data.py      # tar.gz の読み込み、train/valid に層化分割、前処理・データ拡張、DataLoader の作成
├── models.py    # CNN（(3×3 Conv + BatchNorm) × 2 + MaxPool のブロック × 3 + 全結合 × 3）の定義
├── train.py     # 学習ループ（エポックごとに valid で評価し、best エポックのモデルを返す）
├── evaluate.py  # 予測、評価指標、混同行列・学習曲線の描画
└── main.py      # 実行の入口、ログと config.json・metrics.json・図の保存
```

実行: `python src/main.py`
