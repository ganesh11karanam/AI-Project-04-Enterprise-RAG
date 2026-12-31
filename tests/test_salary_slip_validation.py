from app.rag.rag_service import RAGService


def main():

    question = "Where can employees download salary slips?"

    print("\n" + "=" * 90)
    print("SALARY SLIP GENERATION AND VALIDATION DIAGNOSTIC")
    print("=" * 90)

    rag_service = RAGService(top_k=2)

    # Step 1: Retrieve documents

    retrieved_documents = (
        rag_service.retrieval_service.search(question)
    )

    # Step 2: Filter relevant documents

    relevant_documents = (
        rag_service.filter_relevant_documents(
            retrieved_documents
        )
    )

    # Step 3: Build context

    context = rag_service.build_context(
        relevant_documents
    )

    # Step 4: Generate LLM response

    prompt = f"""
You are an enterprise document question-answering system.

Answer using ONLY the supplied context.

Return the shortest complete answer.

If the information is unavailable, return exactly:
Information not available in the provided documents.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    answer = rag_service.llm_service.generate_response(
        prompt
    )

    print("\n1. RAW LLM ANSWER")
    print(repr(answer))

    # Step 5: Validate generated answer

    validation = (
        rag_service.claim_validation_service.validate_answer(
            answer=answer,
            context=context,
            question=question,
            retrieved_documents=relevant_documents
        )
    )

    print("\n2. CLAIM VALIDATION RESULT")
    print(validation)

    # Step 6: Question relevance validation

    relevance = (
        rag_service.question_validator.validate_answer(
            question,
            answer
        )
    )

    print("\n3. QUESTION RELEVANCE RESULT")
    print(relevance)

    print("\n4. FINAL DIAGNOSTIC")

    print("Answer:", answer)

    print(
        "Claim Supported:",
        validation.get("is_fully_supported")
    )

    print(
        "Question Relevant:",
        relevance.get("is_relevant")
    )


if __name__ == "__main__":
    main()