import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from sentence_transformers import SentenceTransformer
import chromadb
import json
import logging
from src.preprocessing import get_data, load_all_data, dedup_data, normalize_genre_overview, convert_dict, DATA_FOLDER
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")

logging.basicConfig(
    level = logging.INFO,
    format = '%(asctime)s- %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

logger.info("## LOADING MODEL ##")
model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection("movies")

logger.info("## LOADING DATA ##")

def build_doc(m):
    return f"{m['title']} ({m['year']}). {', '.join(m['genre_list'])}. {m['overview']}"


lst = get_data(DATA_FOLDER)
logger.info("Data parsed.")
movies_df = load_all_data(lst)
logger.info("Data loaded.")

logger.info("## LABEL PREPROCESSING ##")
movies_df = dedup_data(movies_df)
movies_df = normalize_genre_overview(movies_df)

logger.info("## CONVERTING TO DICT ##")
movies_dict = convert_dict(movies_df)

docs = [build_doc(m) for m in movies_dict]
ids = [str(i) for i in range(1, len(movies_dict) + 1)]

meta = [{"title": m["title"], "year": m["year"], "genres": str(m["genre_list"])} for m in movies_dict]

embeddings = model.encode(docs).tolist()

BATCH_SIZE = 5000
for i in range(0, len(docs), BATCH_SIZE):
    collection.add(
        documents=docs[i:i+BATCH_SIZE],
        embeddings=embeddings[i:i+BATCH_SIZE],
        ids=ids[i:i+BATCH_SIZE],
        metadatas=meta[i:i+BATCH_SIZE],
    )
    logger.info(f"Ingested batch {i // BATCH_SIZE + 1} ({min(i + BATCH_SIZE, len(docs))}/{len(docs)})")

print(f"Ingested {len(docs)} movies")