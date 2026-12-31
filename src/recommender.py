import re
import functools
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os


ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")


@functools.lru_cache(maxsize=1)
def _get_preprocessors():
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    sw = StopWordRemoverFactory().create_stop_word_remover()
    stemmer = StemmerFactory().create_stemmer()
    return sw, stemmer


def _preprocess_query(query: str) -> str:
    text = query.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    sw, stemmer = _get_preprocessors()
    text = sw.remove(text)
    text = stemmer.stem(text)
    return text


def detect_province(query: str, df: pd.DataFrame) -> str | None:
    query_lower = query.lower()
    query_words = set(re.sub(r"[^a-z\s]", " ", query_lower).split())

    for prov in df["provinsi"].dropna().unique():
        if prov.lower() in query_lower:
            return prov

    kota_prov = (
        df[["kota_kabupaten", "provinsi"]]
        .dropna()
        .drop_duplicates()
    )
    for _, row in kota_prov.iterrows():
        kota_words = set(str(row["kota_kabupaten"]).lower().split())
        if query_words & kota_words:
            return row["provinsi"]

    return None


def get_recommendations(
    query: str,
    df: pd.DataFrame,
    vectorizer: TfidfVectorizer,
    sim_matrix: np.ndarray,
    top_n: int = 5,
    filter_kategori: str = None,
    filter_provinsi: str = None,
) -> pd.DataFrame:
    if not filter_provinsi:
        filter_provinsi = detect_province(query, df)

    query_processed = _preprocess_query(query)
    if not query_processed.strip():
        query_processed = query.lower()

    query_vec = vectorizer.transform([query_processed])
    query_scores = cosine_similarity(query_vec, vectorizer.transform(df["content_clean"])).flatten()

    result_df = df.copy()
    result_df["score"] = query_scores

    if filter_kategori and filter_kategori != "Semua":
        result_df = result_df[result_df["kategori"].str.lower() == filter_kategori.lower()]

    if filter_provinsi and filter_provinsi != "Semua":
        result_df = result_df[result_df["provinsi"].str.lower() == filter_provinsi.lower()]

    result_df = result_df[result_df["score"] > 0.0]
    result_df = result_df.sort_values("score", ascending=False).head(top_n)
    return result_df.reset_index(drop=True)


def get_similar_destinations(
    nama_wisata: str,
    df: pd.DataFrame,
    sim_matrix: np.ndarray,
    top_n: int = 5,
) -> pd.DataFrame:
    matches = df[df["nama_wisata"].str.lower() == nama_wisata.lower()]
    if matches.empty:
        return pd.DataFrame()

    idx = matches.index[0]
    scores = list(enumerate(sim_matrix[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    top_indices = [i for i, _ in scores[1: top_n + 1]]
    return df.iloc[top_indices].reset_index(drop=True)


#fungsi saat jalanin pipeline
def save_artifacts(vectorizer, sim_matrix, df):
    os.makedirs(ARTIFACTS_DIR, exist_ok=True)
    with open(os.path.join(ARTIFACTS_DIR, "vectorizer.pkl"), "wb") as f:
        pickle.dump(vectorizer, f)
    np.save(os.path.join(ARTIFACTS_DIR, "sim_matrix.npy"), sim_matrix)
    df.to_csv(os.path.join(ARTIFACTS_DIR, "df_processed.csv"), index=False)
    print(f"[Artifacts] Disimpan ke {ARTIFACTS_DIR}/")
##

def load_artifacts():
    with open(os.path.join(ARTIFACTS_DIR, "vectorizer.pkl"), "rb") as f:
        vectorizer = pickle.load(f)
    sim_matrix = np.load(os.path.join(ARTIFACTS_DIR, "sim_matrix.npy"))
    df = pd.read_csv(os.path.join(ARTIFACTS_DIR, "df_processed.csv"))
    return vectorizer, sim_matrix, df
