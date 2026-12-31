import re
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory


def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    return df


def clean_text(text: str) -> str:
    if pd.isna(text) or text.strip() == "" or text == "Deskripsi tidak ditemukan":
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def remove_stopwords(text: str, stopword_remover) -> str:
    if not text:
        return ""
    return stopword_remover.remove(text)


def stem_text(text: str, stemmer) -> str:
    if not text:
        return ""
    return stemmer.stem(text)


def build_content_features(row: pd.Series) -> str:
    parts = []
    if pd.notna(row.get("provinsi")):
        parts.append(str(row["provinsi"]))
    if pd.notna(row.get("kota_kabupaten")):
        parts.append(str(row["kota_kabupaten"]))
    if pd.notna(row.get("kategori")):
        parts.append(str(row["kategori"]))
    if pd.notna(row.get("nama_wisata")):
        parts.append(str(row["nama_wisata"]))
    return " ".join(parts)


def build_tfidf_matrix(df: pd.DataFrame):
    print("[TF-IDF] Membangun matrix TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(df["content_clean"])
    print(f"         Matrix shape: {tfidf_matrix.shape}")
    return vectorizer, tfidf_matrix


def build_cosine_similarity(tfidf_matrix):
    print("[Cosine] Menghitung Cosine Similarity antar destinasi...")
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    print(f"         Similarity matrix shape: {sim_matrix.shape}")
    return sim_matrix


def preprocess(filepath: str) -> pd.DataFrame:
    print("[1/4] Memuat dataset...")
    df = load_data(filepath)
    print(f"      {len(df)} baris data dimuat.")

    print("[2/4] Memastikan kembali tidak ada duplikat...")
    df = df.drop_duplicates(subset=["nama_wisata"])
    df = df.reset_index(drop=True)

    print("[3/4] Membangun fitur konten")
    df["content_raw"] = df.apply(build_content_features, axis=1)

    print("[4/4] Text preprocessing (lowercase → stopword → stem) dengan Sastrawi...")
    stopword_factory = StopWordRemoverFactory()
    stopword_remover = stopword_factory.create_stop_word_remover()
    stemmer_factory = StemmerFactory()
    stemmer = stemmer_factory.create_stemmer()

    df["content_clean"] = df["content_raw"].apply(clean_text)
    df["content_clean"] = df["content_clean"].apply(lambda t: remove_stopwords(t, stopword_remover))
    df["content_clean"] = df["content_clean"].apply(lambda t: stem_text(t, stemmer))

    mask_empty = df["content_clean"].str.strip() == ""
    df.loc[mask_empty, "content_clean"] = df.loc[mask_empty, "kategori"].fillna("") + " " + \
                                          df.loc[mask_empty, "nama_wisata"].fillna("")
    df.loc[mask_empty, "content_clean"] = df.loc[mask_empty, "content_clean"].str.lower()

    vectorizer, tfidf_matrix = build_tfidf_matrix(df)
    sim_matrix = build_cosine_similarity(tfidf_matrix)

    print(f"      Preprocessing selesai. {len(df)} destinasi siap diproses.")
    return df, vectorizer, sim_matrix
