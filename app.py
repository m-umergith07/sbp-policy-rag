"""Small RAG API: answers questions using the .txt files in docs/."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, Field

CHAT_MODEL = "gemini-3.5-flash-lite"  # small, fast model
EMBED_MODEL = "gemini-embedding-001"

app = FastAPI(title="Monetary Policy Q&A (RAG)")


@lru_cache
def client():
    # reads GEMINI_API_KEY; give up after 20 seconds instead of hanging
    options = types.HttpOptions(timeout=20_000, retry_options=types.HttpRetryOptions(attempts=2))
    return genai.Client(http_options=options)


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


PAGE = """<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SBP Monetary Policy Q&amp;A</title>
<style>
body{font-family:system-ui,sans-serif;max-width:640px;margin:40px auto;padding:0 16px;line-height:1.5}
input,button{font:inherit;padding:10px;box-sizing:border-box}input{width:100%;margin-bottom:8px}
#answer{white-space:pre-wrap;margin-top:20px}details{margin-top:8px}
</style>
<h1>SBP Monetary Policy Q&amp;A</h1>
<p>Ask about the Monetary Policy Statement. Answers come from the document. This is a student project, not an official SBP service.</p>
<form id="f"><input id="q" required minlength="3" maxlength="500" placeholder="What is the policy rate and why?"><button id="b">Ask</button></form>
<div id="answer"></div><div id="sources"></div>
<p><a href="/docs">API documentation</a></p>
<script>
f.onsubmit = async (event) => {
  event.preventDefault();
  b.disabled = true; answer.textContent = "Thinking..."; sources.textContent = "";
  try {
    const r = await fetch("/ask", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({question: q.value})});
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || "HTTP " + r.status);
    answer.textContent = data.answer;
    data.sources.forEach((s, i) => {
      const d = document.createElement("details"), t = document.createElement("summary"), p = document.createElement("p");
      t.textContent = "Source passage " + (i + 1); p.textContent = s.text;
      d.append(t, p); sources.append(d);
    });
  } catch (e) {
    answer.textContent = "Error: " + e.message;
  }
  b.disabled = false;
};
</script>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def home():
    return PAGE


def answer_question(q):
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


@app.post("/ask")
def ask(q: Question):
    try:
        return answer_question(q)
    except errors.APIError as e:
        print(e)  # full details appear in the Vercel logs
        raise HTTPException(502, f"Gemini error {e.code}: {e.message}")
    except HTTPException:
        raise
    except Exception as e:
        print(repr(e))
        raise HTTPException(502, f"Server error: {type(e).__name__}")
