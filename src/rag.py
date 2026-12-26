from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
import streamlit as st

from fastembed import TextEmbedding
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_core.messages import (
    SystemMessage,
    HumanMessage
)

from src.llm import (
    build_history,
    extract_text,
    invoke_model
)

MAX_FILES = 3
MAX_FILE_SIZE = 2 * 1024 * 1024
MAX_TEXT = 50000
MAX_CHUNKS = 120

@st.cache_resource
def get_embedding_model():

    model = TextEmbedding(
        model_name="BAAI/bge-small-en-v1.5",
        threads=1
    )

    return model, Lock()

def normalize(vectors):

    vectors = np.asarray(
        vectors,
        dtype=np.float32
    )

    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True
    )

    return vectors / np.maximum(norms, 1e-12)

def read_document(uploaded_file):

    filename = Path(uploaded_file.name).name

    content = uploaded_file.getvalue()

    if not content or len(content) > MAX_FILE_SIZE:
        raise ValueError("Empty file or file exceeds 2 MB.")

    extension = Path(filename).suffix.lower()

    pages = []

    if extension == ".pdf":

        reader = PdfReader(BytesIO(content))

        if reader.is_encrypted:
            raise ValueError("Encrypted PDFs are unsupported.")

        if len(reader.pages) > 20:
            raise ValueError("PDF files are limited to 20 pages.")

        for index, page in enumerate(
            reader.pages, start=1
        ):

            text = page.extract_text() or ""

            if text.strip():

                pages.append({
                    "source": filename,
                    "page": index,
                    "content": text
                })

            if sum(len(p["content"]) for p in pages) > MAX_TEXT:
                raise ValueError("Document text is too long.")

    elif extension in {
        ".txt", ".csv", ".json", ".md"
    }:

        pages.append({
            "source": filename,
            "page": None,
            "content": content.decode(
                "utf-8-sig",
                errors="replace"
            )
        })

    else:
        raise ValueError("Unsupported file format.")

    if not any(p["content"].strip() for p in pages):
        raise ValueError("No readable text found.")

    return filename, pages

def process_documents(uploaded_files):

    if not uploaded_files:
        raise ValueError("Select at least one document.")

    if len(uploaded_files) > MAX_FILES:
        raise ValueError("Upload a maximum of three files.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120
    )

    files = {}
    chunks = []
    total_chars = 0

    for uploaded_file in uploaded_files:

        filename, pages = read_document(uploaded_file)

        if filename in files:
            raise ValueError("Duplicate filenames.")

        full_text = "\n\n".join(
            page["content"]
            for page in pages
        )

        total_chars += len(full_text)

        if total_chars > MAX_TEXT:
            raise ValueError(
                "Combined document limit is 50,000 characters."
            )

        files[filename] = full_text

        for page in pages:

            parts = splitter.split_text(
                page["content"]
            )

            for part in parts:

                chunks.append({
                    "source": filename,
                    "page": page["page"],
                    "content": part
                })

    if not chunks:
        raise ValueError("No text chunks found.")

    if len(chunks) > MAX_CHUNKS:
        raise ValueError("Too many document chunks.")

    model, lock = get_embedding_model()

    # Serialise access to the shared model.
    with lock:

        embeddings = list(
            model.passage_embed(
                [chunk["content"] for chunk in chunks],
                batch_size=8
            )
        )

    vectors = normalize(embeddings)

    # Returned data belongs to the current session.
    # It must never be stored in a global cache.
    return {
        "files": files,
        "chunks": chunks,
        "vectors": vectors
    }

def retrieve_context(llm, workspace, history, question):

    if workspace is None:
        raise ValueError("Process your documents first.")

    search_question = question

    if history:

        rewritten = invoke_model(
            llm,
            [
                SystemMessage(
                    content=(
                        "Rewrite the latest question as a standalone "
                        "document search query. Do not answer it."
                    )
                ),
                *build_history(history),
                HumanMessage(content=question)
            ]
        )

        search_question = (
            extract_text(rewritten).strip() or question
        )[:2000]

    model, lock = get_embedding_model()

    with lock:

        query_vectors = list(
            model.query_embed([search_question])
        )

    query_vector = normalize(query_vectors)[0]

    scores = workspace["vectors"] @ query_vector

    best_indices = np.argsort(-scores)[:4]

    sources = []
    context_parts = []

    for number, index in enumerate(
        best_indices, start=1
    ):

        chunk = workspace["chunks"][int(index)]

        source = {
            "id": number,
            **chunk
        }

        sources.append(source)

        context_parts.append(
            f"[Source {number}]\n"
            f"File: {chunk['source']}\n"
            f"Page: {chunk['page'] or 'N/A'}\n"
            f"Content: {chunk['content']}"
        )

    return "\n\n".join(context_parts), sources