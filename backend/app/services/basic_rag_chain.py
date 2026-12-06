"""
Step 1: Foundational LangChain LCEL RAG Chain for GitHub Repositories.

Builds a linear pipe (`|`) chain:
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm (or extractive RunnableLambda fallback)
    | StrOutputParser()
"""

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from app.services.rag_graph import _build_chat_model
from app.services.vector_store import get_vector_store

CODE_RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful codebase assistant. Answer the question using ONLY the "
            "retrieved repository snippets below. Cite exact `file_path:Lstart-Lend` locations.\n\n"
            "Context:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


def format_docs(docs: list[Document]) -> str:
    """Format retrieved Chroma Documents into a single context string with line citations."""
    if not docs:
        return "No matching snippets found in the indexed repository."
    blocks: list[str] = []
    for doc in docs:
        meta = doc.metadata or {}
        citation = meta.get("citation") or meta.get("file_path") or "unknown"
        lang = meta.get("language") or "text"
        snippet = meta.get("original_source") or meta.get("raw_snippet") or doc.page_content
        blocks.append(f"[{citation} ({lang})]\n{snippet}")
    return "\n\n---\n\n".join(blocks)


def _fallback_responder(prompt_value) -> str:
    """Deterministic Runnable fallback when no GROQ_API_KEY / GEMINI_API_KEY is configured."""
    messages = prompt_value.to_messages()
    system_text = str(messages[0].content) if messages else ""
    question_text = str(messages[-1].content) if len(messages) > 1 else ""
    return (
        f"[Extractive Chain Fallback — no LLM API key configured]\n"
        f"Question: {question_text}\n\n"
        f"Retrieved {system_text.split('Context:', 1)[-1].strip()}"
    )


def build_basic_rag_chain(repo_id: str, k: int = 4) -> Runnable:
    """
    Create a standard LangChain Expression Language (LCEL) RAG chain
    scoped to a single indexed repository in Chroma.
    """
    vector_store = get_vector_store()
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k, "filter": {"repo_id": repo_id}},
    )

    llm, _ = _build_chat_model()
    model_or_fallback: Runnable = llm if llm is not None else RunnableLambda(_fallback_responder)

    chain: Runnable = (
        {
            "context": retriever | RunnableLambda(format_docs),
            "question": RunnablePassthrough(),
        }
        | CODE_RAG_PROMPT
        | model_or_fallback
        | StrOutputParser()
    )
    return chain


def ask_with_basic_chain(repo_id: str, question: str, k: int = 4) -> str:
    """Invoke the LCEL RAG chain synchronously with a natural-language question."""
    chain = build_basic_rag_chain(repo_id=repo_id, k=k)
    return chain.invoke(question)
