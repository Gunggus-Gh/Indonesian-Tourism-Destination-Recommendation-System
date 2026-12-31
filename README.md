Aplikasi web ini merekomendasikan destinasi wisata di Indonesia berdasarkan kata kunci pengguna, misalnya "pantai di bali". Metode yang digunakan adalah content-based filtering dengan TF-IDF dan cosine similarity.

Aplikasi dibangun dengan Python, Streamlit, scikit-learn, pandas, NumPy, Sastrawi, PyMongo, dan MongoDB Atlas. Versi library tercantum di requirements.txt. Antarmuka berada di app.py, proses persiapan data di pipeline.py, logika utama di folder src, dataset di folder data, dan hasil pengolahan di folder artifacts.

Data yang digunakan berisi 1.025 destinasi wisata di Indonesia. Pengguna dapat menyaring hasil berdasarkan kategori dan provinsi, serta mengatur jumlah rekomendasi dari 3 sampai 10, dengan nilai bawaan 5.
