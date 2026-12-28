"""Small RAG API: answers questions using the .txt files in docs/."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from google import genai
from pydantic import BaseModel, Field

CHAT_MODEL = "gemini-3.8-flash"
EMBED_MODEL = "gemini-embedding-001"

app = FastAPI(title="Monetary Policy Q&A (RAG)")


@lru_cache
def client():
    return genai.Client()  # reads the GEMINI_API_KEY environment variable


def embed(texts):
    vectors = []
    for i in range(0, len(texts), 50):
        result = client().models.embed_content(model=EMBED_MODEL, contents=texts[i:i + 50])
        vectors += [e.values for e in result.embeddings]
    vectors = np.array(vectors)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@lru_cache
def index():
    """Split documents into overlapping chunks and embed them once."""
    chunks = []
    for path in sorted(Path(__file__).parent.glob("docs/*.txt")):
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        for start in range(0, len(text), 800):
            chunks.append({"source": path.name, "text": text[start:start + 1000]})
    if not chunks:
        raise HTTPException(500, "No .txt files with text found in docs/")
    return chunks, embed([c["text"] for c in chunks])


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


@app.get("/", include_in_schema=False)
def home():
    return RedirectResponse("/docs")


@app.post("/ask")
def ask(q: Question):
    chunks, vectors = index()
    scores = vectors @ embed([q.question])[0]  # cosine similarity
    top = [chunks[i] for i in scores.argsort()[::-1][:4]]
    context = "\n\n".join(f"[{c['source']}] {c['text']}" for c in top)
    prompt = (
        "Answer using only the context. If the answer is not there, say you don't know.\n\n"
        f"Context:\n{context}\n\nQuestion: {q.question}"
    )
    reply = client().models.generate_content(model=CHAT_MODEL, contents=prompt)
    return {"answer": reply.text, "sources": top}
