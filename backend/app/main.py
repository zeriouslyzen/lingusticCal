from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any

from backend.services.tokenizer import BPETokenizer
from backend.services.model import MiniTransformer
from backend.services.knn import SymbolClusterer

app = FastAPI(title="Linguistic Archaeology Decipherment Tool")

# CORS for local dev
app.add_middleware(
	CORSMiddleware,
	allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)

tokenizer = BPETokenizer()
model = MiniTransformer(vocab_size=tokenizer.vocab_size)
clusterer = SymbolClusterer()


class TokenizeRequest(BaseModel):
	text: str


class PredictRequest(BaseModel):
	text: str
	top_k: int = 5
	max_new_tokens: int = 64


class FeedbackRequest(BaseModel):
	text: str
	accepted_hypothesis: str | None = None
	rejected_hypotheses: List[str] | None = None


@app.get("/")
async def root() -> Dict[str, str]:
	return {"status": "ok"}


@app.post("/tokenize")
async def tokenize(req: TokenizeRequest) -> Dict[str, Any]:
	tokens = tokenizer.encode(req.text)
	return {"tokens": tokens}


@app.post("/predict")
async def predict(req: PredictRequest) -> Dict[str, Any]:
	ids = tokenizer.encode(req.text)
	# ensure model head/emb can handle new tokens learned by tokenizer
	model.ensure_vocab_size(getattr(tokenizer, 'vocab_size', len(tokenizer.symbol_to_id)))
	hypotheses = model.generate(ids, max_new_tokens=req.max_new_tokens, top_k=req.top_k)
	decoded = [tokenizer.decode(h) for h in hypotheses]
	return {"hypotheses": decoded}


@app.post("/feedback")
async def feedback(req: FeedbackRequest) -> Dict[str, str]:
	# Placeholder: persist feedback to file for later fine-tuning
	return {"status": "received"}
