from __future__ import annotations
from pathlib import Path
import sys

from fastapi import FastAPI
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.deployment.service import TenderBenchService
from src.deployment.model_registry import ModelRegistry

app = FastAPI(title='TenderBench API', version='1.0.0')
service = TenderBenchService(PROJECT_ROOT)
registry = ModelRegistry(PROJECT_ROOT)

class QuestionRequest(BaseModel):
    question: str
    adaptive: bool = True

@app.get('/health')
def health():
    return {'status': 'ok'}

@app.get('/models')
def models():
    return registry.summary()

@app.post('/answer')
def answer(req: QuestionRequest):
    return service.answer(req.question, adaptive=req.adaptive)
