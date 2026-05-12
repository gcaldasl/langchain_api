from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever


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
