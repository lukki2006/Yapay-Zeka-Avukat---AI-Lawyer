import json
import os
import re
import time
import webbrowser
from threading import Lock, Timer

from flask import Flask, jsonify, request, send_from_directory
from google import genai
from google.genai import types
import numpy as np
from pypdf import PdfReader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_VECTORS = os.path.join(BASE_DIR, "avukat_rag_vectors.npy")
CACHE_META = os.path.join(BASE_DIR, "avukat_rag_meta.json")

app = Flask(__name__)

APP_TITLE = "Avukat Yapay Zeka"
EMBEDDING_MODEL = "gemini-embedding-001"
CHAT_MODEL = "gemini-3.5-flash-lite"
CHUNK_SIZE = 2400
CHUNK_OVERLAP = 350
TOP_K = 6

state_lock = Lock()
rag_state = {"chunks": [], "embeddings": None, "files": []}


def normalize_vectors(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1e-10
    return arr / norms


def load_cache():
    if os.path.exists(CACHE_VECTORS) and os.path.exists(CACHE_META):
        try:
            with open(CACHE_META, "r", encoding="utf-8") as f:
                meta = json.load(f)
            with state_lock:
                rag_state["chunks"] = meta.get("chunks", [])
                rag_state["files"] = meta.get("files", [])
                rag_state["embeddings"] = np.load(CACHE_VECTORS)
            print(f"[CACHE] Önbellekten {len(rag_state['chunks'])} parça yüklendi.")
        except Exception as e:
            print(f"[CACHE] Önbellek okunamadı: {type(e).__name__}: {e}")


def save_cache():
    if rag_state["embeddings"] is not None:
        np.save(CACHE_VECTORS, rag_state["embeddings"])
        with open(CACHE_META, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "chunks": rag_state["chunks"],
                    "files": rag_state["files"],
                },
                f,
                ensure_ascii=False,
            )


def extract_pdf_text(file_storage) -> str:
    file_storage.stream.seek(0)
    reader = PdfReader(file_storage.stream)
    if getattr(reader, "is_encrypted", False):
        try:
            reader.decrypt("")
        except Exception:
            raise ValueError("PDF dosyası şifreli ve açılamadı.")

    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            txt = page.extract_text() or ""
        except Exception:
            txt = ""
        if txt.strip():
            pages.append(f"[Sayfa {idx}] {txt}")
    return "\n".join(pages)


def chunk_text(text: str, source: str) -> list[dict]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    chunks = []
    start = 0
    step = max(1, CHUNK_SIZE - CHUNK_OVERLAP)
    chunk_num = 1
    while start < len(cleaned):
        part = cleaned[start : start + CHUNK_SIZE].strip()
        if part:
            chunks.append({
                "source": source,
                "chunk_index": chunk_num,
                "text": part,
            })
            chunk_num += 1
        start += step
    return chunks


def embed_batch_with_retry(client: genai.Client, texts: list[str], max_retries: int = 4) -> np.ndarray:
    retries = 0
    while True:
        try:
            res = client.models.embed_content(model=EMBEDDING_MODEL, contents=texts)
            vectors = [emb.values for emb in res.embeddings]
            return normalize_vectors(np.array(vectors, dtype=np.float32))
        except Exception as e:
            err_str = str(e)
            if ("429" in err_str or "RESOURCE_EXHAUSTED" in err_str) and retries < max_retries:
                retries += 1
                print(f"  [429 HIZ SINIRI] Deneme {retries}/{max_retries}, 15 saniye bekleniyor...")
                time.sleep(15)
            else:
                raise e


def get_embeddings(client: genai.Client, texts: list[str]) -> np.ndarray:
    all_vectors = []
    batch_size = 20
    total = len(texts)

    for i in range(0, total, batch_size):
        batch = texts[i : i + batch_size]
        norm_batch = embed_batch_with_retry(client, batch)
        all_vectors.append(norm_batch)
        print(f"  -> İndekslenen parça: {min(i + batch_size, total)} / {total}")

    return np.vstack(all_vectors)


@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/status", methods=["GET"])
def status():
    with state_lock:
        return jsonify({
            "app_name": APP_TITLE,
            "files": list(rag_state["files"]),
            "total_chunks": len(rag_state["chunks"]),
        })


@app.route("/upload", methods=["POST"])
def upload():
    api_key = (request.form.get("api_key") or os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return jsonify({"error": "API anahtarı eksik. Lütfen Gemini API anahtarını girin."}), 400

    uploaded_files = request.files.getlist("files")
    if not uploaded_files:
        return jsonify({"error": "Yüklenecek PDF dosyası seçilmedi."}), 400

    new_chunks = []
    added_files = []
    skipped_empty_files = []
    skipped_duplicate_files = []

    with state_lock:
        existing_files = set(rag_state["files"])

    for f in uploaded_files:
        filename = (f.filename or "").strip()
        if not filename:
            continue
        if not filename.lower().endswith(".pdf"):
            return jsonify({"error": f"Yalnızca PDF dosyaları kabul edilir: {filename}"}), 400
        if filename in existing_files:
            skipped_duplicate_files.append(filename)
            continue

        try:
            text = extract_pdf_text(f)
        except Exception as e:
            print(f"[PDF OKUMA HATA] {filename}: {type(e).__name__}: {e}")
            return jsonify({"error": f"{filename} PDF'i okunamadı: {type(e).__name__}: {e}"}), 400

        if not text.strip():
            skipped_empty_files.append(filename)
            continue

        chunks = chunk_text(text, filename)
        if chunks:
            new_chunks.extend(chunks)
            added_files.append(filename)
            existing_files.add(filename)

    if not new_chunks:
        if skipped_empty_files:
            return jsonify({
                "error": "Seçilen PDF'lerden seçilebilir metin çıkarılamadı (taranmış/görüntü PDF olabilir): "
                + ", ".join(skipped_empty_files)
            }), 400
        if skipped_duplicate_files:
            return jsonify({
                "error": "Bu dosya zaten indekslenmiş: " + ", ".join(skipped_duplicate_files)
            }), 400
        return jsonify({"error": "Yeni veya metin çıkarılabilir PDF içeriği bulunamadı."}), 400

    print(f"[{APP_TITLE}] Toplam {len(new_chunks)} parça indekslenecek...")
    try:
        client = genai.Client(api_key=api_key)
        vectors = get_embeddings(client, [c["text"] for c in new_chunks])

        with state_lock:
            rag_state["chunks"].extend(new_chunks)
            rag_state["embeddings"] = (
                vectors
                if rag_state["embeddings"] is None
                else np.vstack([rag_state["embeddings"], vectors])
            )
            rag_state["files"].extend(added_files)
            save_cache()
            files_snapshot = list(rag_state["files"])
            total_chunks = len(rag_state["chunks"])

        print(f"[TAMAMLANDI] {len(added_files)} dosya eklendi. Toplam parça: {total_chunks}")
        return jsonify({"files": files_snapshot, "total_chunks": total_chunks})
    except Exception as e:
        err_msg = f"{type(e).__name__}: {e}"
        print(f"[UPLOAD HATA] {err_msg}")
        return jsonify({"error": f"İndeksleme hatası: {err_msg}"}), 500


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    question = (data.get("question") or "").strip()
    api_key = (data.get("api_key") or os.getenv("GEMINI_API_KEY") or "").strip()

    if not api_key:
        return jsonify({"error": "API anahtarı eksik."}), 400
    if not question:
        return jsonify({"error": "Soru alanı boş olamaz."}), 400

    with state_lock:
        all_chunks = list(rag_state["chunks"])
        all_embeddings = None if rag_state["embeddings"] is None else rag_state["embeddings"].copy()

    if not all_chunks or all_embeddings is None:
        return jsonify({"error": "Önce en az bir PDF dokümanı yükleyip indekslemelisiniz."}), 400

    try:
        client = genai.Client(api_key=api_key)
        q_vec = get_embeddings(client, [question])[0]
        scores = np.dot(all_embeddings, q_vec)
        top_idx = np.argsort(scores)[::-1][:TOP_K]

        contexts = []
        citations = []
        for i in top_idx:
            c = all_chunks[i]
            score_val = float(scores[i])
            contexts.append(c)
            citations.append({
                "source": c["source"],
                "chunk_index": c.get("chunk_index", int(i) + 1),
                "score": round(score_val, 3),
                "excerpt": c["text"][:320] + ("..." if len(c["text"]) > 320 else ""),
            })

        context_block = "\n\n---\n\n".join(
            f"[Dosya: {c['source']} | Parça #{c.get('chunk_index', 0)}]\n{c['text']}"
            for c in contexts
        )

        system_prompt = (
            f"Senin adın '{APP_TITLE}'. Yalnızca sana verilen PDF belge parçalarına dayanarak "
            "hukuki bilgilendirme sağlayan bir asistansın.\n"
            "Kurallar:\n"
            "1. Cevabını her zaman Türkçe ver ve yalnızca bağlamdaki PDF metinlerine sadık kal.\n"
            "2. Yüklenen PDF belgelerinde yer almayan hiçbir kural, madde veya yorum üretme; bilgi yoksa "
            "'Yüklenen PDF belgelerinde bu soruya dair yeterli bilgi bulunmuyor.' de.\n"
            "3. Her açıklamanın sonunda ilgili yüklü dosya adını ve parça numarasını "
            "(örneğin: [Kaynak: <dosya_adı>, Parça #<numara>]) açıkça refere et.\n"
            "4. Kısa bir not olarak bunun resmi hukuki danışmanlık yerine geçmediğini belirt."
        )

        response = client.models.generate_content(
            model=CHAT_MODEL,
            contents=(
                f"YÜKLÜ PDF BELGE PARÇALARI:\n{context_block}\n\n"
                f"KULLANICI SORUSU:\n{question}"
            ),
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.15,
            ),
        )

        sources = sorted(set(c["source"] for c in contexts))
        return jsonify({
            "answer": (response.text or "").strip(),
            "sources": sources,
            "citations": citations,
        })
    except Exception as e:
        err_msg = f"{type(e).__name__}: {e}"
        print(f"[ASK HATA] {err_msg}")
        return jsonify({"error": f"Sorgu hatası: {err_msg}"}), 500


@app.route("/clear", methods=["POST"])
def clear():
    with state_lock:
        rag_state["chunks"] = []
        rag_state["embeddings"] = None
        rag_state["files"] = []
        for path in (CACHE_VECTORS, CACHE_META):
            if os.path.exists(path):
                os.remove(path)
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    load_cache()
    Timer(1.2, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    app.run(host="127.0.0.1", port=5000, debug=False)