from sentence_transformers import SentenceTransformer
import chromadb
import json
import logging
from src.preprocessing import get_data,load_all_data, dedup_data, normalize_genre_overview, convert_dict, DATA_FOLDER

logging.basicConfig(
    level = logging.INFO,
    format = '%(asctime)s- %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

logger.info("## LOADING MODEL ##")
model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_db")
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

collection.add(documents=docs, embeddings=embeddings, ids=ids, metadatas=meta)
print(f"Ingested {len(docs)} movies")