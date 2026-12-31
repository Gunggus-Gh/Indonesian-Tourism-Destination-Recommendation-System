import os
import re
import sys
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))

ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")


@st.cache_resource(show_spinner="Memuat model rekomendasi...")
def load_model():
    from src.recommender import load_artifacts
    return load_artifacts()


def artifacts_ready() -> bool:
    return (
        os.path.exists(os.path.join(ARTIFACTS_DIR, "vectorizer.pkl"))
        and os.path.exists(os.path.join(ARTIFACTS_DIR, "sim_matrix.npy"))
        and os.path.exists(os.path.join(ARTIFACTS_DIR, "df_processed.csv"))
    )


# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Travel Recommendation",
    layout="wide",
)

# ── Custom CSS ───────────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    .hero {
        background: linear-gradient(135deg, #3a0078 0%, #6a0dad 50%, #9b30ff 100%);
        border-radius: 16px;
        padding: 2.5rem 2rem;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(74, 0, 130, 0.25);
    }
    .hero-title {
        color: white;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        letter-spacing: -0.5px;
    }
    .hero-sub {
        color: rgba(255,255,255,0.8);
        font-size: 1rem;
        margin: 0;
    }

    .search-box {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        margin-bottom: 1.5rem;
    }

    .card {
        background: white;
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 2px 12px rgba(0,0,0,0.08);
        margin-bottom: 1.2rem;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        height: 100%;
    }
    .card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 24px rgba(74, 0, 130, 0.15);
    }
    .card-img {
        width: 100%;
        height: 180px;
        object-fit: cover;
        display: block;
    }
    .card-body {
        padding: 1rem 1.1rem 1.1rem;
    }
    .card-title {
        font-weight: 700;
        color: #2d0060;
        font-size: 1rem;
        margin-bottom: 0.5rem;
        line-height: 1.3;
    }
    .card-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        margin-bottom: 0.6rem;
    }
    .badge-kategori {
        background: linear-gradient(135deg, #6a0dad, #9b30ff);
        color: white;
        border-radius: 20px;
        padding: 3px 10px;
        font-size: 0.72rem;
        font-weight: 600;
    }
    .badge-lokasi {
        background: #f0e6ff;
        color: #6a0dad;
        border-radius: 20px;
        padding: 3px 10px;
        font-size: 0.72rem;
        font-weight: 500;
    }
    .card-kota {
        color: #888;
        font-size: 0.78rem;
        margin-bottom: 0.5rem;
        display: flex;
        align-items: center;
        gap: 4px;
    }
    .card-desc {
        color: #555;
        font-size: 0.82rem;
        line-height: 1.55;
    }

    .result-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 1rem;
    }
    .result-count {
        background: #f0e6ff;
        color: #6a0dad;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.82rem;
        font-weight: 600;
    }
    .source-tag {
        font-size: 0.75rem;
        color: #aaa;
        margin-bottom: 1rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #faf5ff !important;
    }
    section[data-testid="stSidebar"] * {
        color: #2d0060 !important;
    }
    section[data-testid="stSidebar"] .sidebar-info,
    section[data-testid="stSidebar"] .sidebar-info * {
        color: white !important;
    }
    .sidebar-info {
        background: linear-gradient(135deg, #6a0dad, #9b30ff);
        color: white;
        border-radius: 10px;
        padding: 1rem;
        font-size: 0.85rem;
        line-height: 1.7;
    }

    /* Streamlit overrides */
    div[data-testid="stTextInput"] input {
        border-radius: 8px !important;
        border: 1.5px solid #e0c8ff !important;
        font-size: 0.95rem !important;
        padding: 0.6rem 1rem !important;
    }
    div[data-testid="stTextInput"] input:focus {
        border-color: #9b30ff !important;
        box-shadow: 0 0 0 3px rgba(155,48,255,0.1) !important;
    }
    div[data-testid="stButton"] button[kind="primary"] {
        background: linear-gradient(135deg, #6a0dad, #9b30ff) !important;
        border: none !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
        padding: 0.55rem 1rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Hero header ───────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
        <p class="hero-title">Sistem Rekomendasi Pariwisata di Indonesia</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Guard ─────────────────────────────────────────────────────
if not artifacts_ready():
    st.warning(
        "Model belum dibuat. Jalankan pipeline terlebih dahulu:\n\n"
        "```bash\npython pipeline.py\n```"
    )
    st.stop()

# ── Load model ───────────────────────────────────────────────
vectorizer, sim_matrix, df = load_model()

# ── Sidebar ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### Pengaturan")
    top_n = st.slider("Jumlah Rekomendasi", min_value=3, max_value=10, value=5)
    st.markdown("---")
    st.markdown(
        '<div class="sidebar-info">'
        '<b>Dibuat oleh:</b><br>'
        'I Gusti Gde Bagus Bhadrika Artawibawa<br>'
        'NIM. 2208561052<br>'
        'Universitas Udayana'
        '</div>',
        unsafe_allow_html=True,
    )


# ── Helper: render kartu destinasi ───────────────────────────
def render_card(row, nomor: int):
    deskripsi = row.get("deskripsi_bersih", "")
    if pd.isna(deskripsi) or deskripsi == "Deskripsi tidak ditemukan":
        deskripsi = "Deskripsi belum tersedia."

    image_url = row.get("Image_Path", "")
    img_html = ""
    if pd.notna(image_url) and str(image_url).startswith("http"):
        img_html = (
            f'<img class="card-img" src="{image_url}" '
            'onerror="this.style.display=\'none\'">'
        )

    kota = row.get("kota_kabupaten", "")
    kota_html = f'<div class="card-kota">📍 {kota}</div>' if pd.notna(kota) and str(kota).strip() else ""

    desc_text = re.sub(r'<[^>]+>', '', str(deskripsi))

    st.html(
        f"""
        <div class="card">
            <div style="position:relative;">
                {img_html}
                <div style="position:absolute;top:10px;left:10px;background:linear-gradient(135deg,#6a0dad,#9b30ff);
                    color:white;font-weight:700;font-size:0.85rem;width:30px;height:30px;border-radius:50%;
                    display:flex;align-items:center;justify-content:center;box-shadow:0 2px 6px rgba(0,0,0,0.3);">
                    {nomor}
                </div>
            </div>
            <div class="card-body">
                <div class="card-title">{row['nama_wisata']}</div>
                <div class="card-badges">
                    <span class="badge-kategori">{row.get('kategori','')}</span>
                    <span class="badge-lokasi">{row.get('provinsi','')}</span>
                </div>
                {kota_html}
                <div class="card-desc">{desc_text}</div>
            </div>
        </div>
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
            * {{
                font-family: 'Plus Jakarta Sans', sans-serif;
            }}
            .card {{
                background: white;
                border-radius: 12px;
                overflow: hidden;
                box-shadow: 0 2px 12px rgba(0,0,0,0.08);
                margin-bottom: 1.2rem;
                height: 100%;
            }}
            .card-body {{
                padding: 1rem 1.1rem 1.1rem;
            }}
            .card-title {{
                font-weight: 700;
                color: #2d0060;
                font-size: 1rem;
                margin-bottom: 0.5rem;
                line-height: 1.3;
            }}
            .card-badges {{
                display: flex;
                flex-wrap: wrap;
                gap: 6px;
                margin-bottom: 0.6rem;
            }}
            .badge-kategori {{
                background: linear-gradient(135deg, #6a0dad, #9b30ff);
                color: white;
                border-radius: 20px;
                padding: 3px 10px;
                font-size: 0.72rem;
                font-weight: 600;
            }}
            .badge-lokasi {{
                background: #f0e6ff;
                color: #6a0dad;
                border-radius: 20px;
                padding: 3px 10px;
                font-size: 0.72rem;
                font-weight: 500;
            }}
            .card-kota {{
                color: #888;
                font-size: 0.78rem;
                margin-bottom: 0.5rem;
            }}
            .card-desc {{
                color: #555;
                font-size: 0.82rem;
                line-height: 1.55;
            }}
            .card-img {{
                width: 100%;
                height: 180px;
                object-fit: cover;
                display: block;
            }}
        </style>
        """
    )


# ── Search interface ──────────────────────────────────────────
col1, col2 = st.columns([5, 1])
with col1:
    query = st.text_input(
        "Kata kunci",
        placeholder="Masukkan kata kunci",
        label_visibility="collapsed",
    )
with col2:
    search_btn = st.button("🔎 Cari", width="stretch", type="primary")

if search_btn and query.strip():
    from src.recommender import get_recommendations, detect_province
    from src.mongodb_handler import get_similar_from_db

    detected_province = detect_province(query, df)

    best_match = get_recommendations(
        query=query,
        df=df,
        vectorizer=vectorizer,
        sim_matrix=sim_matrix,
        top_n=1,
    )

    if best_match.empty:
        st.info("Tidak ada destinasi yang cocok dengan kata kunci tersebut. Coba kata kunci lain.")
    else:
        selected_wisata = best_match.iloc[0]["nama_wisata"]
        kategori_terbaik = best_match.iloc[0].get("kategori", "")

        try:
            from src.mongodb_handler import get_destinasi_by_names

            similar_list = get_similar_from_db(selected_wisata)
            similar_names = [selected_wisata] + [item["nama_wisata"] for item in similar_list]

            docs = get_destinasi_by_names(similar_names)
            results = pd.DataFrame(docs)

            if kategori_terbaik and not results.empty:
                results = results[results["kategori"].str.lower() == str(kategori_terbaik).lower()]

            if detected_province and not results.empty:
                results = results[results["provinsi"].str.lower() == detected_province.lower()]

            results = results.head(top_n).reset_index(drop=True)

            if results.empty:
                st.info("Tidak ditemukan destinasi dengan filter yang dipilih. Coba kata kunci lain.")
            else:
                st.markdown(
                    f'<div class="result-header">'
                    f'<span style="font-weight:600;color:#2d0060;">Rekomendasi untuk &nbsp;<i>"{query}"</i></span>'
                    f'<span class="result-count">{len(results)} destinasi</span>'
                    f'</div>'
                    f'<div class="source-tag">🗄️ Sumber data: MongoDB Atlas</div>',
                    unsafe_allow_html=True,
                )

                # Tampilkan dalam grid 2 kolom
                cols = st.columns(2)
                for i, (_, row) in enumerate(results.iterrows()):
                    with cols[i % 2]:
                        render_card(row, nomor=i + 1)

        except Exception:
            st.error("Gagal terhubung ke MongoDB. Periksa koneksi Anda.")

elif search_btn:
    st.warning("Masukkan kata kunci terlebih dahulu.")
