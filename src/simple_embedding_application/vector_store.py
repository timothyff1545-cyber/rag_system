
import chromadb
import uuid

from .config import CHROMA_PATH, COLLECTION_NAME
from .embeddings import generate_embeddings


# Create persistent ChromaDB client
client = chromadb.PersistentClient(
    path=CHROMA_PATH
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)


def store_chunks(chunks, filename):

    texts = [item["text"] for item in chunks]

    vectors = generate_embeddings(texts)

    ids = [str(uuid.uuid4()) for _ in texts]

    metadatas = [
        {
            "filename": filename,
            "page": item["page"]
        }
        for item in chunks
    ]

    collection.add(
        ids=ids,
        documents=texts,
        embeddings=vectors,
        metadatas=metadatas
    )

    return len(texts)


def search_chunks(question, top_k=4):

    if collection.count() == 0:
        return []

    question_vector = generate_embeddings([question])[0]

    results = collection.query(
        query_embeddings=[question_vector],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved_chunks.append({
            "text": document,
            "filename": metadata["filename"],
            "page": metadata["page"],
            "distance": round(distance, 4)
        })

    return retrieved_chunks
