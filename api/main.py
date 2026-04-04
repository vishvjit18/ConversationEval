"""FastAPI entrypoint — Ocean Across evaluation API."""
from __future__ import annotations

import os
from contextlib import asynccontextmanager

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers import evaluate, facets, results, runs
from db.session import init_db

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="Ocean Across Evaluation API",
    description="Scores conversations across behavioral facets",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(evaluate.router, prefix="/api/v1")
app.include_router(facets.router, prefix="/api/v1")
app.include_router(results.router, prefix="/api/v1")
app.include_router(runs.router, prefix="/api/v1")


@app.get("/api/v1/health")
async def health():
    model_name = os.getenv("MODEL_NAME", "llama3.2:3b-instruct-q4_K_M")
    base = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    ollama_ok = False
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{base}/api/tags")
            ollama_ok = r.status_code == 200
    except Exception:
        ollama_ok = False

    return {
        "status": "ok",
        "model": model_name,
        "ollama": "reachable" if ollama_ok else "unreachable",
    }
