from langchain_openai import ChatOpenAI
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_agent
from langchain.tools import tool as make_tool
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.vectorstores import VectorStoreRetriever

# Singleton checkpointer. Holds all session histories in memory.
# Replace with SqliteSaver or RedisSaver for production to survive restarts.
_checkpointer = MemorySaver()

_SYSTEM_PROMPT = (
    "You are a helpful assistant. "
    "Use the tools available to answer questions. "
    "Prefer the document_retriever tool for questions about an uploaded document."
)


def build_agent(model: str, openai_api_key: str, retriever: VectorStoreRetriever | None = None):
    tools = [DuckDuckGoSearchRun()]

    if retriever is not None:
        @make_tool
        def document_retriever(query: str) -> str:
            """Search the uploaded document for relevant information."""
            docs = retriever.invoke(query)
            return "\n\n".join(d.page_content for d in docs)

        tools.append(document_retriever)

    llm = ChatOpenAI(model=model, temperature=0, api_key=openai_api_key)
    return create_agent(llm, tools, system_prompt=_SYSTEM_PROMPT, checkpointer=_checkpointer)


def session_config(session_id: str) -> dict:
    return {"configurable": {"thread_id": session_id}}


def delete_session(session_id: str) -> None:
    _checkpointer.delete_thread(config=session_config(session_id))
