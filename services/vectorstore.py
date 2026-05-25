from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever
from config import Settings


def build_faiss_retriever(
    docs: list[Document],
    embedding_model: str,
    openai_api_key: str,
    k: int,
) -> VectorStoreRetriever:
    embeddings = OpenAIEmbeddings(
        model=embedding_model,
        api_key=openai_api_key,
    )
    vectorstore = FAISS.from_documents(docs, embeddings)
    return vectorstore.as_retriever(search_kwargs={"k": k})


def build_chroma_retriever(doc_id: str, settings: Settings) -> VectorStoreRetriever:
    embeddings = OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key,
    )
    vectorstore = Chroma(
        collection_name="documents",
        embedding_function=embeddings,
        persist_directory=settings.chroma_path,
    )
    return vectorstore.as_retriever(
        search_kwargs={"k": settings.retriever_k, "filter": {"doc_id": doc_id}}
    )
