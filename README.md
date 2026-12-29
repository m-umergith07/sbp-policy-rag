# Monetary Policy Q&A (RAG API)

A small retrieval-augmented generation API built with FastAPI and Gemini.

**How it works:** documents in `docs/` are split into overlapping chunks and embedded.
Each question is embedded, the 4 closest chunks are found by cosine similarity,
and the model answers from those chunks only. The response includes the sources.

## Run locally
    pip install -r requirements.txt
    export GEMINI_API_KEY=your_key
    uvicorn app:app --reload

Open https://sbp-policy-rag.vercel.app/
