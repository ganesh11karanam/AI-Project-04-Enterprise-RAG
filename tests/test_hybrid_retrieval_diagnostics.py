from app.rag.rag_service import RAGService


def main():

    question = "Where can employees download salary slips?"

    print("\n" + "=" * 90)
    print("RAG CONTEXT DIAGNOSTIC")
    print("=" * 90)

    rag_service = RAGService(top_k=2)

    retrieved_documents = rag_service.retrieval_service.search(
        question
    )

    print("\n1. RETRIEVED DOCUMENTS")

    for index, document in enumerate(
        retrieved_documents,
        start=1
    ):

        print(f"\nDocument {index}")
        print("Source:", document["metadata"].get("source"))
        print("Distance:", document.get("distance"))
        print("BM25:", document.get("bm25_score"))
        print("Keyword Coverage:", document.get("keyword_coverage"))

    relevant_documents = (
        rag_service.filter_relevant_documents(
            retrieved_documents
        )
    )

    print("\n2. DOCUMENTS AFTER RELEVANCE FILTER")

    print("Number of documents:", len(relevant_documents))

    context = rag_service.build_context(
        relevant_documents
    )

    print("\n3. FINAL CONTEXT SENT TO LLM")

    print(context)


if __name__ == "__main__":
    main()