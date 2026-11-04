```
api/
├── main.py     # FastAPI のエンドポイント定義、起動時のモデル読み込み
├── ml.py       # モデルの読み込み・前処理・推論（モデル定義と前処理は src のものを使う）
└── schemas.py  # request / response の形式
```

起動（プロジェクトのルートで）: `uvicorn api.main:app --port 8000`
