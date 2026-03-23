from sentence_transformers import SentenceTransformer
import chromadb
from ollama import Client as OllamaClient
from typing import Tuple
import time
import json 
import uuid
from datetime import datetime


model = SentenceTransformer("all-MiniLM-L6-v2")
chroma = chromadb.PersistentClient(path="./chroma_db")
collection = chroma.get_collection("movies")
ollama_model = "llama3.2:3b"
ollama_client = OllamaClient()
LOGS_PATH = "logs/interactions.jsonl"

def retrieve(query: str, k = 5) -> Tuple[list, list]:
    emb = model.encode([query]).tolist()

    results = collection.query(query_embeddings=emb, n_results = k)
    return results["documents"][0], results["metadata"][0]



