from typing import Tuple
import re 
from pathlib import Path 
import os

import pandas as pd
import numpy as np

DATA_FOLDER  = Path(__file__).parent / ".." / "base_data"


def normalize_text(lst):
    return [re.sub(r"[^a-z\s]", "", re.sub(r"[\/,&\-]", " ", item.strip().lower())) for item in lst]

def get_data(DATA_FOLDER) -> list:
    print("fetching available data files...")
    all_files = os.listdir(DATA_FOLDER)
    movie_files = [(str(DATA_FOLDER) + '/') + file for file in all_files if file.startswith("movies_")]
    print("Files found: ")
    for file in movie_files:
        print(file + "\n")
    return movie_files

def load_all_data(movie_files) -> pd.DataFrame:
    print("Loading data...")
    dfs = []
    for file in movie_files:
        print(f"Loading {file}...")
        temp_df = pd.read_csv(file)
        dfs.append(temp_df)

    print("All files loaded!")
    print("Creating dataset...")

    movies = pd.concat(dfs, ignore_index=True)
    movies = movies.reset_index()
    print("Dataset created sucessfully!")
    return movies

def dedup_data(movies: pd.DataFrame) -> pd.DataFrame:
    print("Deduping data...")
    print(f"Original length: {len(movies)}")
    movies_deduped = movies.drop_duplicates()
    movies_filtered = movies_deduped.dropna(subset = ["genres", "overview"])
    print(f"Filtered length: {len(movies_filtered)}")
    return movies_filtered

def normalize_genre_overview(movies: pd.DataFrame) -> pd.DataFrame:
    print("Normalizing genre data...")
    
    movies["genres"] = movies.genres.str.split("|")
    movies["genre_list"] = movies["genres"].apply(normalize_text)

    movies["overview"] = movies["overview"].str.lower().str.replace(r'[^a-z\s]','',regex=True)

    return movies

def convert_dict(df: pd.DataFrame) -> dict:
    df_dict = df.to_dict(orient = "records")

    return df_dict