import numpy as np
import pandas as pd
import sys
import os
import random  # <-- TAMBAHAN: Untuk mengacak rekomendasi alternatif
from flask import Flask, request, jsonify
from sentence_transformers import SentenceTransformer

# =====================================================================
# 1. INISIALISASI MODEL EMBEDDING MULTILINGUAL LOKAL
# =====================================================================
print("Memuat model embedding multilingual lokal...", file=sys.stderr)
model_embedding = SentenceTransformer('sentence-transformers/paraphrase-multilingual-mpnet-base-v2')

# =====================================================================
# 2. MEMBACA DATASET
# =====================================================================
nama_file = 'dataset_buku_vektor_genre_indo (1).csv'

if not os.path.exists(nama_file):
    print(f"Error: File '{nama_file}' tidak ditemukan di folder proyek Anda!", file=sys.stderr)
    sys.exit()

print(f"Sedang memuat dataset {nama_file}...", file=sys.stderr)
df = pd.read_csv(nama_file)

# =====================================================================
# 3. PARSING KOORDINAT VEKTOR KE MEMORI LOKAL
# =====================================================================
print("Menyiapkan koordinat vektor AI...", file=sys.stderr)
koleksi_buku = []
for index, row in df.iterrows():
    vector_string = str(row.get('book_vector', ''))
    if vector_string and vector_string != 'nan':
        vector_array = np.fromstring(vector_string, sep=',')

        koleksi_buku.append({
            "title": row.get('title', ''),
            "authors": row.get('authors', ''),
            "genre": row.get('genre', ''),
            "description": row.get('description', 'Sinopsis tidak tersedia untuk buku ini.'),
            "vector": vector_array
        })

print(f"Berhasil memuat {len(koleksi_buku)} buku ke memori!\n", file=sys.stderr)

# Variable Global untuk mengingat query terakhir user (untuk fitur random API)
QUERY_TERAKHIR = ""

# =====================================================================
# 4. FUNGSI HITUNG COSINE SIMILARITY
# =====================================================================
def cosine_similarity(v1, v2):
    if v1.shape != v2.shape:
        return 0.0
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))


# =====================================================================
# 5. FUNGSI REKOMENDASI (VERSI CERDAS + FITUR RANDOM)
# =====================================================================
def dapatkan_rekomendasi(input_pengguna):
    global QUERY_TERAKHIR
    input_lower = input_pengguna.lower()

    # Kata kunci pemicu jika user/Laravel meminta buku alternatif / acak
    pemicu_random = ['lainnya', 'lain', 'random', 'acak', 'rekomendasi lain', 'buku lain']
    minta_random = any(pemicu in input_lower for pemicu in pemicu_random)

    # Logika menentukan query efektif
    if minta_random and QUERY_TERAKHIR != "":
        query_efektif = QUERY_TERAKHIR
        tipe_pencarian = "random_alternative"
    else:
        QUERY_TERAKHIR = input_pengguna
        query_efektif = input_pengguna
        tipe_pencarian = "normal_search"

    # --- TAHAP A: QUERY EXPANSION ---
    query_lower_efektif = query_efektif.lower()
    kata_kunci_tambahan = []

    kamus_suasana = {
        'fantasi': ['fantasy', 'magic', 'sihir', 'penyihir', 'naga', 'dragon', 'wizard', 'peri', 'dunia lain', 'supernatural'],
        'romantis': ['romance', 'love', 'cinta', 'romansa', 'pacaran', 'baper', 'perasaan', 'heart', 'relationship'],
        'aksi': ['action', 'adventure', 'petualangan', 'perang', 'bertarung', 'fight', 'tembak', 'pedang', 'thriller'],
        'misteri': ['mystery', 'crime', 'detektif', 'detective', 'teka-teki', 'pembunuhan', 'murder', 'clue'],
        'komedi': ['comedy', 'humor', 'lucu', 'kocak', 'ngakak', 'satire', 'funny', 'comic']
    }

    nuansa_dicari = {
        'fantasi': any(kata in query_lower_efektif for kata in kamus_suasana['fantasi']),
        'romantis': any(kata in query_lower_efektif for kata in kamus_suasana['romantis']),
        'aksi': any(kata in query_lower_efektif for kata in kamus_suasana['aksi']),
        'misteri': any(kata in query_lower_efektif for kata in kamus_suasana['misteri']),
        'komedi': any(kata in query_lower_efektif for kata in kamus_suasana['komedi'])
    }

    for nuansa, terdeteksi in nuansa_dicari.items():
        if terdeteksi:
            kata_kunci_tambahan.append(kamus_suasana[nuansa][0])
            kata_kunci_tambahan.append(kamus_suasana[nuansa][1])

    query_diperluas = query_efektif
    if kata_kunci_tambahan:
        query_diperluas += " " + " ".join(kata_kunci_tambahan)

    vektor_user = model_embedding.encode(query_diperluas)
    daftar_skor = []

    # --- TAHAP B: VECTOR SEARCH + LOGIKA BONUS SKOR ---
    for buku in koleksi_buku:
        skor_mentah = cosine_similarity(vektor_user, buku['vector'])

        genre_buku = str(buku['genre']).lower()
        judul_buku = str(buku['title']).lower()

        jumlah_match = 0
        total_nuansa_diminta = sum(nuansa_dicari.values())

        if total_nuansa_diminta > 1:
            for nuansa, diminta in nuansa_dicari.items():
                if diminta:
                    if any(k in genre_buku or k in judul_buku for k in [kamus_suasana[nuansa][0], kamus_suasana[nuansa][1]]):
                        jumlah_match += 1

            if jumlah_match == total_nuansa_diminta and total_nuansa_diminta >= 3:
                skor_mentah += 0.45
            elif jumlah_match == total_nuansa_diminta and total_nuansa_diminta == 2:
                skor_mentah += 0.30
            elif jumlah_match > 1:
                skor_mentah += 0.10

        daftar_skor.append((skor_mentah, buku))

    daftar_skor.sort(key=lambda x: x[0], reverse=True)

    # --- TAHAP C: PEMILIHAN HASIL ---
    rekomendasi_top3 = []
    
    if minta_random:
        # Ambil Top 15 buku paling relevan, acak posisinya, lalu potong ambil 3 saja
        kandidat_teratas = daftar_skor[:15]
        random.shuffle(kandidat_teratas)
        kandidat_terpilih = kandidat_teratas[:3]
    else:
        kandidat_terpilih = daftar_skor[:3]

    for skor, buku in kandidat_terpilih:
        confidence = (skor - 0.3) / (0.8 - 0.3)
        confidence = max(0.0, min(1.0, confidence))
        rekomendasi_top3.append((buku, confidence))

    return rekomendasi_top3, tipe_pencarian


# =====================================================================
# 6. FLASK API ENDPOINTS
# =====================================================================
app = Flask(__name__)

@app.route('/', methods=['GET'])
def health_check():
    return jsonify({
        "status": "ok",
        "total_buku": len(koleksi_buku),
    })

@app.route('/rekomendasi', methods=['POST'])
def rekomendasi_endpoint():
    data = request.get_json(silent=True) or {}
    query = (data.get('query') or '').strip()

    if not query:
        return jsonify({"error": "Field 'query' tidak boleh kosong."}), 400

    # Menangkap hasil rekomendasi dan tipe pencariannya (normal/random)
    hasil, tipe_pencarian = dapatkan_rekomendasi(query)

    response = {
        "query": query,
        "search_type": tipe_pencarian,  # Memberitahu Laravel apakah ini hasil normal atau acakan
        "results": [
            {
                "title": buku['title'],
                "authors": buku['authors'],
                "genre": buku['genre'],
                "description": buku['description'],
                "confidence": round(float(confidence), 4),
            }
            for buku, confidence in hasil
        ]
    }
    return jsonify(response)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8001, debug=False)