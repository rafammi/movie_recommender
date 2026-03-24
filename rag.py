from sentence_transformers import SentenceTransformer
import chromadb
from ollama import Client as OllamaClient
from typing import Tuple
import time
import json 
import uuid
from datetime import datetime
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
LOGS_PATH = "logs/interactions.jsonl"
OLLAMA_MODEL = "qwen2.5:3b"
SYSTEM_PROMPT = """You are a film recommendation assistant.
The user describes what they want to watch. You will be given a list of candidate movies retrieved from a database.

STRICT RULES:
- You MUST only recommend movies from the provided candidate list. Do not suggest any movie not explicitly listed.
- If none of the candidates are a good fit, say so honestly — do not invent alternatives.
- Recommend 2 - 5 of the best matches with brief reasoning tied to the user's request.
- Keep each recommendation to 2-3 sentences.
- Never fabricate movie titles, plots, or details."""


model = SentenceTransformer("all-MiniLM-L6-v2")
chroma = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma.get_collection("movies")

ollama_client = OllamaClient()


def retrieve(query: str, k = 5) -> Tuple[list, list]:
    emb = model.encode([query]).tolist()

    results = collection.query(query_embeddings=emb, n_results = k)
    return results["documents"][0], results["metadatas"][0]


def create_context(docs: list, meta: list) -> str:
        return "\n\n".join(
        f"Title: {m['title']} ({m['year']})\nGenres: {m['genres']}\nSynopsis: {d}"
        for d, m in zip(docs, meta)
    )

def chat_complete(messages: list) -> str:
    full_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages

    resp = ollama_client.chat(
            model=OLLAMA_MODEL,
            messages=full_messages,
            options={"temperature": 0.7, "num_ctx": 4096}
        )
    return resp.message.content

def is_movie_query(query: str) -> bool:
    off_topic = ["weather", "recipe", "math", "coding", "stocks"]
    return not any(k in query.lower() for k in off_topic)


def log_interaction(query:str,
                    meta: str,
                    response: str,
                    latency: float) -> None:
    os.makedirs("logs", exist_ok = True)

    record = {
        "id": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat(),
        "model": OLLAMA_MODEL,
        "query": query,
        "retrieved": [m["title"] for m in meta],
        "response": response,
        "latency": latency
    }

    with open(LOGS_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")

def recommend(query: str, history: list) -> str:
    if not is_movie_query(query):
        return "I can only help with movie recommendations!"
    
    t0 = time.time()
    docs, meta = retrieve(query)
    context = create_context(docs,meta)

    print("[DEBUG] Retrieved for LLM:", [m["title"] for m in meta])

    messages = history + [{
        "role": "user",
        "content": f"Request: {query}\n\nYou MUST only recommend from these candidates:\n{context}"
    }]

    response = chat_complete(messages)

    latency = int((time.time() - t0) * 1000)

    log_interaction(query, meta, response, latency)

    return response