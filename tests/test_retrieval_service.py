from app.retrieval.retrieval_service import RetrievalService


service = RetrievalService(top_k=3)

questions = [
    "How do employees apply for leave?",
    "Who approves leave requests?",
    "How frequently are salaries processed?",
    "Where can employees download salary slips?"
]

for question in questions:

    print("\n" + "=" * 70)
    print("USER QUESTION:", question)
    print("=" * 70)

    results = service.search(question)

    for index, result in enumerate(results, start=1):

        print("\nRESULT:", index)
        print("SOURCE:", result["metadata"]["source"])
        print("CHUNK:", result["metadata"]["chunk_number"])
        print("DISTANCE:", round(result["distance"], 4))
        print("CONTENT:", result["text"])

print("\nRETRIEVAL TEST COMPLETED")