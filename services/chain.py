from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser, PydanticOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import VectorStoreRetriever
from schemas.response import AnswerResponse

answer_parser = PydanticOutputParser(pydantic_object=AnswerResponse)

_PROMPT = ChatPromptTemplate.from_template(
    "Answer the question using ONLY the context below. "
    "If the answer is not present, set answer to \"I don't know\", "
    "confidence to \"low\", and source_pages to [].\n\n"
    "{format_instructions}\n\n"
    "Context:\n{context}\n\n"
    "Question: {question}"
).partial(format_instructions=answer_parser.get_format_instructions())


def _format_docs(docs) -> str:
    return "\n\n".join(
        f"[Page {d.metadata.get('page', '?')}]\n{d.page_content}"
        for d in docs
    )


def build_qa_chain(retriever: VectorStoreRetriever, model: str, openai_api_key: str):
    llm = ChatOpenAI(model=model, temperature=0, api_key=openai_api_key)
    return (
        {"context": retriever | _format_docs, "question": RunnablePassthrough()}
        | _PROMPT
        | llm
        | StrOutputParser()
    )
