import os
from functools import lru_cache
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from FlagEmbedding import BGEM3FlagModel

MODEL_NAME = os.getenv("MODEL_NAME", "BAAI/bge-m3")
USE_FP16 = os.getenv("USE_FP16", "true").lower() == "true"

@lru_cache(maxsize=1)
def model():
    return BGEM3FlagModel(MODEL_NAME, use_fp16=USE_FP16)

app = FastAPI(title="BGE-M3 Embedding API")

class EmbedRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=128)

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}

@app.post("/embeddings")
def embeddings(req: EmbedRequest):
    try:
        result = model().encode(req.texts, batch_size=min(16, len(req.texts)), return_dense=True, return_sparse=False, return_colbert_vecs=False)
        vectors = result["dense_vecs"].tolist()
        return {"vectors": vectors, "dimension": len(vectors[0])}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
