import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"

import warnings
warnings.filterwarnings("ignore")

import logging
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

from rag import retrieve, recommend


QUERY = 'a wealthy businessman with a dark secret double life and violent psychopathic fantasies. Released in the 2000s'

docs, meta = retrieve(QUERY)

print("=" * 60)
print("Retrieved movies:")
for m in meta:
    print(f"{m['title']} ({m['year']}) \n")


print("=" * 60)
print("LLM response")
response = recommend(QUERY, history=[])
print(response)