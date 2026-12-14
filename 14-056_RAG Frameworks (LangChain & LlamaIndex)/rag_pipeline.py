"""
RAG Frameworks (LangChain & LlamaIndex)
Facilitator model solution for the composable LangChain RAG pipeline.
"""

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.vectorstores import InMemoryVectorStore


def condense_follow_up(chat_history: list[tuple[str, str]], follow_up: str) -> str:
    """
    Rewrites a follow-up question into a standalone query using the latest chat turn.
    """
    if not chat_history:
        return follow_up.strip()

    last_user, last_assistant = chat_history[-1]
    return f"{follow_up.strip()} (Prior context: {last_user} -> {last_assistant})"


def build_vector_retriever(docs: list[Document], k: int = 2):
    """
    Indexes LangChain Document objects into an InMemoryVectorStore and returns a retriever.
    """
    embeddings = DeterministicFakeEmbedding(size=64)
    vector_store = InMemoryVectorStore(embedding=embeddings)
    vector_store.add_documents(docs)
    return vector_store.as_retriever(search_kwargs={"k": k})


def run_cited_rag(retriever, question: str, mock_answer: str) -> dict[str, object]:
    """
    Retrieves relevant documents, runs an LCEL prompt->model->parser chain,
    and returns both the answer and formatted source provenance citations.
    """
    retrieved_docs = retriever.invoke(question)

    context_text = "\n".join(
        f"[{doc.metadata['source_id']}] {doc.page_content}"
        for doc in retrieved_docs
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Answer the IT support question using ONLY the provided context. "
            "Cite [source_id] tags.\n\nContext:\n{context}"
        ),
        ("human", "{question}"),
    ])

    llm = FakeListChatModel(responses=[mock_answer])
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context_text, "question": question})

    citations = [
        f"{doc.metadata['source_id']} ({doc.metadata['file_name']}, p. {doc.metadata['page']})"
        for doc in retrieved_docs
    ]

    return {
        "answer": answer,
        "citations": citations,
    }


if __name__ == "__main__":
    it_docs = [
        Document(
            page_content="All remote connections to internal servers require the corporate VPN.",
            metadata={"source_id": "IT-01", "file_name": "security_policy.pdf", "page": 4}
        ),
        Document(
            page_content="Password resets can be completed via the self-service portal or IT helpdesk.",
            metadata={"source_id": "IT-02", "file_name": "access_guide.pdf", "page": 1}
        ),
        Document(
            page_content="Company laptops must have full-disk encryption enabled before travel.",
            metadata={"source_id": "IT-03", "file_name": "travel_security.pdf", "page": 2}
        ),
    ]

    retriever = build_vector_retriever(it_docs, k=2)

    history = [
        ("How do I connect from home?", "You must use the corporate VPN [IT-01].")
    ]
    standalone_query = condense_follow_up(history, "What if I forget my login credentials?")
    print("=== STANDALONE QUERY ===")
    print(standalone_query)

    result = run_cited_rag(
        retriever=retriever,
        question=standalone_query,
        mock_answer="You can reset forgotten credentials through the self-service portal or IT helpdesk [IT-02]."
    )
    print("\n=== RAG OUTPUT ===")
    print("Answer:", result["answer"])
    print("Citations:", result["citations"])