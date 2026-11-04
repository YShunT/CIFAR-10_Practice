from pydantic import BaseModel, Field, HttpUrl


class URIRequest(BaseModel):
    uris: list[HttpUrl] = Field(min_length=1, examples=[["https://example.com/cat.png"]])


class Prediction(BaseModel):
    classification_results: list[str]
    score: list[float]


class PredictionResponse(BaseModel):
    predictions: list[Prediction]
