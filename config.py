from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openai_api_key: str
    openai_model: str = "gpt-3.5-turbo"
    openai_embedding_model: str = "text-embedding-3-small"
    chunk_size: int = 1000
    chunk_overlap: int = 150
    retriever_k: int = 4
    vector_store: str = "chroma"
    chroma_path: str = "./chroma_db"
    pinecone_api_key: str = ""
    pinecone_index_name: str = "langchain-qa"
    model_config = SettingsConfigDict(env_file=".env")


settings = Settings()
