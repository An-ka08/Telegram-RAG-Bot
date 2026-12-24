
import os
import uuid

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DOCS_DIR = "documents"
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "study_documents"

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

print("Загружаем модель embeddings...")
model = SentenceTransformer(MODEL_NAME)
print("Модель загружена!")

client = chromadb.PersistentClient(path=CHROMA_DIR)


def extract_text(path):
    if path.lower().endswith(".pdf"):
        reader = PdfReader(path)
        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    if path.lower().endswith(".txt"):
        with open(path, "r", encoding="utf-8") as file:
            return file.read()

    return ""


def split_text(text, chunk_size=900, overlap=150):
    text = text.replace("\r\n", "\n")
    paragraphs = [
        p.strip()
        for p in text.split("\n")
        if p.strip()
    ]

    chunks = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            if current:
                chunks.append(current)
                current = ""

            start = 0
            while start < len(paragraph):
                end = start + chunk_size
                chunks.append(paragraph[start:end])
                start += chunk_size - overlap

        elif len(current) + len(paragraph) + 1 <= chunk_size:
            current += ("\n" if current else "") + paragraph

        else:
            chunks.append(current)
            current = paragraph

    if current:
        chunks.append(current)

    return chunks


def load_chunks():
    chunks = []

    if not os.path.isdir(DOCS_DIR):
        os.makedirs(DOCS_DIR)
        print("Создана папка documents.")
        return chunks

    for filename in os.listdir(DOCS_DIR):
        path = os.path.join(DOCS_DIR, filename)

        if not os.path.isfile(path):
            continue

        if not filename.lower().endswith((".txt", ".pdf")):
            continue

        text = extract_text(path)

        if not text.strip():
            continue

        parts = split_text(text)

        for index, part in enumerate(parts):
            chunks.append({
                "text": part,
                "source": filename,
                "chunk": index
            })

    return chunks


def build_index():
    chunks = load_chunks()

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    if not chunks:
        print("Документы не найдены.")
        return

    texts = [item["text"] for item in chunks]

    print("Создаём embeddings...")
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    collection.add(
        ids=[str(uuid.uuid4()) for _ in chunks],
        documents=texts,
        metadatas=[
            {
                "source": item["source"],
                "chunk": item["chunk"]
            }
            for item in chunks
        ],
        embeddings=embeddings.tolist()
    )

    print(f"Индекс построен. Фрагментов: {len(chunks)}")


def search(query, top_k=2):
    if not query or not query.strip():
        return []

    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception:
        return []

    if collection.count() == 0:
        return []

    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(top_k, collection.count())
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    found = []

    for text, metadata, distance in zip(
        documents, metadatas, distances
    ):
        if distance <= 0.75:
            found.append((text, metadata))

    return found
