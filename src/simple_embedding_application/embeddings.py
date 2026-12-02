
from sentence_transformers import SentenceTransformer

from .config import EMBEDDING_MODEL


# Load model once when this module is imported
embedding_model = SentenceTransformer(EMBEDDING_MODEL)


def generate_embeddings(texts):

    vectors = embedding_model.encode(
        texts,
        normalize_embeddings=True
    )

    return vectors.tolist()
