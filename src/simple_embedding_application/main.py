
import time

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from .pdf_processor import process_pdf
from .vector_store import store_chunks
from .rag import generate_answer


app = FastAPI(
    title="PDF RAG Assistant",
    description="A simple PDF-based RAG application",
    version="1.0.0"
)


class Question(BaseModel):
    question: str


@app.get("/")
def home():
    return {
        "message": "PDF RAG Assistant is running!"
    }


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    content = await file.read()

    try:
        chunks = process_pdf(content)
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to process this PDF"
        )

    if not chunks:
        raise HTTPException(
            status_code=400,
            detail="No text found in PDF"
        )

    total_chunks = store_chunks(
        chunks,
        file.filename
    )

    return {
        "filename": file.filename,
        "total_chunks": total_chunks,
        "message": "PDF embedded and stored successfully"
    }


@app.post("/ask")
async def ask_question(data: Question):

    start = time.time()

    try:
        result = await generate_answer(data.question)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    return {
        "question": data.question,
        "answer": result["answer"],
        "sources": result["sources"],
        "latency": round(time.time() - start, 2)
    }
