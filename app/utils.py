from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os


def load_pdf_as_documents(pdf_path):
    reader = PdfReader(pdf_path)
    pages = []

    for page in reader.pages:
        try:
            txt = page.extract_text()
        except:
            txt = ""
        if txt:
            pages.append(txt)

    full = "\n\n".join(pages)
    return [
        Document(
            page_content=full,
            metadata={"source": os.path.basename(pdf_path)}
        )
    ]


def split_documents(docs, chunk_size=800, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(docs)
