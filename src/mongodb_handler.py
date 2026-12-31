import os
import numpy as np
import pandas as pd
from pymongo import MongoClient, UpdateOne
from dotenv import load_dotenv

load_dotenv()


def get_client() -> MongoClient:
    uri = os.getenv("MONGODB_URI", "mongodb://localhost:27017/")
    client = MongoClient(
        uri,
        serverSelectionTimeoutMS=30000,
        connectTimeoutMS=30000,
        socketTimeoutMS=30000,
    )
    return client


def get_db():
    client = get_client()
    db_name = os.getenv("MONGODB_DB", "wisata_indonesia")
    return client[db_name]


def save_destinasi(df: pd.DataFrame):
    db = get_db()
    col = db[os.getenv("MONGODB_COLLECTION_WISATA", "destinasi")]
    col.drop()

    records = df.to_dict(orient="records")
    for r in records:
        for k, v in r.items():
            if isinstance(v, float) and np.isnan(v):
                r[k] = None

    col.insert_many(records)
    print(f"[MongoDB] {len(records)} destinasi disimpan ke koleksi '{col.name}'.")


def save_similarity_scores(df: pd.DataFrame, sim_matrix: np.ndarray):
    db = get_db()
    col = db[os.getenv("MONGODB_COLLECTION_SIMILARITY", "cosine_similarity")]
    col.drop()

    operations = []
    for i, row in df.iterrows():
        scores = sim_matrix[i]
        top_indices = np.argsort(scores)[::-1][1:51]
        top_similar = [
            {
                "nama_wisata": df.iloc[j]["nama_wisata"],
                "score": float(scores[j]),
            }
            for j in top_indices
        ]
        operations.append(
            UpdateOne(
                {"nama_wisata": row["nama_wisata"]},
                {"$set": {"nama_wisata": row["nama_wisata"], "top_similar": top_similar}},
                upsert=True,
            )
        )

    if operations:
        col.bulk_write(operations)
    print(f"[MongoDB] Cosine similarity top-50 disimpan untuk {len(df)} destinasi.")


def get_all_destinasi() -> list:
    db = get_db()
    col = db[os.getenv("MONGODB_COLLECTION_WISATA", "destinasi")]
    return list(col.find({}, {"_id": 0}))


def get_destinasi_by_names(names: list) -> list:
    db = get_db()
    col = db[os.getenv("MONGODB_COLLECTION_WISATA", "destinasi")]
    docs = list(col.find({"nama_wisata": {"$in": names}}, {"_id": 0}))
    order_map = {name: i for i, name in enumerate(names)}
    docs.sort(key=lambda d: order_map.get(d["nama_wisata"], 9999))
    return docs


def get_similar_from_db(nama_wisata: str) -> list:
    db = get_db()
    col = db[os.getenv("MONGODB_COLLECTION_SIMILARITY", "cosine_similarity")]
    doc = col.find_one({"nama_wisata": nama_wisata}, {"_id": 0})
    if doc:
        return doc.get("top_similar", [])
    return []


def test_connection() -> bool:
    try:
        client = get_client()
        client.admin.command("ping")
        print("[MongoDB] Koneksi berhasil!")
        return True
    except Exception as e:
        print(f"[MongoDB] Koneksi gagal: {e}")
        return False
