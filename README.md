# Linguistic Archaeology Decipherment Tool

A full-stack, portfolio-ready project exploring decipherment of ancient/undeciphered scripts. It combines a custom tokenizer, a tiny transformer, and symbol-pattern clustering with a clean web UI.

- Backend: FastAPI + PyTorch (Apple Silicon friendly)
- Frontend: React (Vite + TypeScript)
- Algorithms: Byte-level tokenizer stub (BPE-ready), mini decoder-only transformer (causal self-attention), NumPy KMeans for symbol clusters

## Quickstart (macOS M1/M2)

- Prereqs: Python 3.11+ (3.13 tested), Node 18+, Git

```bash
# 1) Create venv and install backend deps
cd "/Users/deshonjackson/Desktop/MYfirst project"
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r backend/requirements.txt

# 2) Install frontend deps
cd frontend
npm install

# 3) Run backend (new terminal)
cd "/Users/deshonjackson/Desktop/MYfirst project"
source .venv/bin/activate
uvicorn backend.app.main:app --reload --port 8000

# 4) Run frontend (separate terminal)
cd "/Users/deshonjackson/Desktop/MYfirst project/frontend"
npm run dev
```

- UI: http://localhost:5173
- API: http://127.0.0.1:8000

## API
- GET `/` → health `{ "status": "ok" }`
- POST `/tokenize` → `{ text }` → `{ tokens: number[] }`
- POST `/predict` → `{ text, top_k?, max_new_tokens? }` → `{ hypotheses: string[] }`
- POST `/feedback` → `{ text, accepted_hypothesis?, rejected_hypotheses? }` → `{ status: "received" }`

Notes:
- Tokenizer grows its vocab dynamically; model layers expand output head/embeddings accordingly.
- KV cache is omitted in this initial service build for stability; can be reintroduced for faster inference.

## Project Layout
- `backend/app/main.py` – FastAPI app and routes
- `backend/services/tokenizer.py` – Byte-level tokenizer stub (BPE-ready)
- `backend/services/model.py` – Mini transformer (causal attention) + dynamic vocab growth
- `backend/services/knn.py` – Lightweight NumPy KMeans for symbol clustering
- `frontend/` – React + Vite + TS scaffold
- `data/` – datasets (placeholder)
- `scripts/` – utilities (placeholder)

## Roadmap
- Week 1: Data + BPE tokenizer + vectorization
- Week 2: Mini-transformer + clustering + tests
- Week 3: React UI integration + visualizations + feedback logging
- Week 4: Polish, docs, deploy

## Repository
- GitHub: https://github.com/zeriouslyzen/lingusticCal.git
