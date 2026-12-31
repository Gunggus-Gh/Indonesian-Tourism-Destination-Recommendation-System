import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "wisata_indonesia_final.csv")


def main():
    print("=" * 60)
    print("  PIPELINE: Sistem Rekomendasi Destinasi Pariwisata")
    print("=" * 60)

    print("\n[TAHAP 1 & 2] Preprocessing Data + TF-IDF + Cosine Similarity")
    from src.preprocess import preprocess
    from src.recommender import save_artifacts
    df, vectorizer, sim_matrix = preprocess(DATA_PATH)

    print("\n[TAHAP 3] Menyimpan Artifacts Lokal")
    save_artifacts(vectorizer, sim_matrix, df)

    print("\n[TAHAP 4] Menyimpan ke MongoDB")
    from src.mongodb_handler import test_connection, save_destinasi, save_similarity_scores
    if test_connection():
        save_destinasi(df)
        save_similarity_scores(df, sim_matrix)
    else:
        print("[WARNING] MongoDB tidak tersedia. Periksa koneksi dan file .env.")

    print("\n" + "=" * 60)
    print("  Pipeline selesai! Jalankan aplikasi dengan:")
    print("  streamlit run app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
