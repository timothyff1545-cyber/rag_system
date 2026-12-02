
from google import genai

from .config import GENAI_API_KEY, GEMINI_MODEL, TOP_K
from .vector_store import search_chunks


if not GENAI_API_KEY:
    raise ValueError("GENAI_API_KEY is missing in .env")

gemini = genai.Client(
    api_key=GENAI_API_KEY
)


async def generate_answer(question):

    # Retrieve relevant chunks
    chunks = search_chunks(question, TOP_K)

    if not chunks:
        return {
            "answer": "No PDF content has been uploaded yet.",
            "sources": []
        }

    # Prepare context
    context = "\n\n".join(
        chunk["text"] for chunk in chunks
    )

    prompt = f"""
    You are a helpful PDF assistant.

    Answer using ONLY the provided context.
    Do not make up information.

    If the answer is not available in the context,
    say: "The uploaded PDF does not contain this information."

    Context:
    {context}

    Question:
    {question}
    """

    response = await gemini.aio.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    sources = [
        {
            "filename": chunk["filename"],
            "page": chunk["page"],
            "distance": chunk["distance"]
        }
        for chunk in chunks
    ]

    return {
        "answer": response.text,
        "sources": sources
    }
