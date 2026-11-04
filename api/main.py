from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile

from api.ml import CIFAR10Classifier, open_image
from api.schemas import Prediction, PredictionResponse, URIRequest

classifier = CIFAR10Classifier()


@asynccontextmanager
async def lifespan(app):
    # リクエストごとに読み込むと遅いので、起動時に 1 回だけ読み込む
    classifier.load()
    yield


app = FastAPI(title="CIFAR-10 Classification API", lifespan=lifespan)


def to_response(images):
    results = classifier.predict(images)
    return PredictionResponse(
        predictions=[
            Prediction(classification_results=[label], score=[score])
            for label, score in results
        ]
    )


def load_image(content, name):
    try:
        return open_image(content)
    except OSError: 
        raise HTTPException(status_code=400, detail=f"画像として読み込めません: {name}")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/prediction/image", response_model=PredictionResponse)
def predict_image(
    # /docs でファイル選択欄を出すため、各要素を format: binary として API 仕様に書き出す
    files: list[UploadFile] = File(..., json_schema_extra={"items": {"type": "string", "format": "binary"}}),
):
    images = [load_image(file.file.read(), file.filename) for file in files]
    return to_response(images)


@app.post("/prediction/uri", response_model=PredictionResponse)
def predict_uri(request: URIRequest):
    images = []
    with httpx.Client(timeout=10, follow_redirects=True) as client:
        for uri in request.uris:
            try:
                response = client.get(str(uri))
                response.raise_for_status()
            except httpx.HTTPError as e:
                raise HTTPException(status_code=400, detail=f"画像を取得できません: {uri} ({e})")
            images.append(load_image(response.content, uri))
    return to_response(images)
