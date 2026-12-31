from app.rag.rag_service import RAGService


rag = RAGService(top_k=2)


questions = [
    "How do employees apply for leave?",
    "Who approves leave requests?",
    "How frequently are salaries processed?",
    "Where can employees download salary slips?",
    "What is the company's international travel policy?"
]


for question in questions:

    print("\n" + "=" * 75)
    print("USER QUESTION:", question)
    print("=" * 75)

    result = rag.generate_answer(question)

    print("\nGENERATED ANSWER:")
    print(result["answer"])
    print("\nANSWER VALIDATION:")
    print(result.get("validation", "Validation information unavailable"))

    print("\nSOURCE REFERENCES:")

    for source in result["sources"]:

        print(
            f"Source: {source['source']} | "
            f"Chunk: {source['chunk']} | "
            f"Distance: {source['distance']}"
        )

print("\nCOMPLETE RAG PIPELINE EXECUTION FINISHED")