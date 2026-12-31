from app.retrieval.retrieval_service import RetrievalService


service = RetrievalService(top_k=3)


# Define test questions and expected relevant documents
test_cases = [
    {
        "question": "How do employees apply for leave?",
        "relevant_sources": [
            "Employee_Leave_Policy.txt",
            "Employee_Leave_Policy.pdf"
        ]
    },
    {
        "question": "Who approves leave requests?",
        "relevant_sources": [
            "Employee_Leave_Policy.txt",
            "Employee_Leave_Policy.pdf"
        ]
    },
    {
        "question": "How frequently are salaries processed?",
        "relevant_sources": [
            "Employee_Payroll_Policy.docx"
        ]
    },
    {
        "question": "Where can employees download salary slips?",
        "relevant_sources": [
            "Employee_Payroll_Policy.docx"
        ]
    }
]


precision_scores = []
recall_scores = []
mrr_scores = []


for test_case in test_cases:

    question = test_case["question"]
    relevant_sources = set(test_case["relevant_sources"])

    results = service.search(question)

    retrieved_sources = [
        result["metadata"]["source"]
        for result in results
    ]

    relevant_retrieved = [
        source for source in retrieved_sources
        if source in relevant_sources
    ]

    # Precision@K
    precision = (
        len(relevant_retrieved) / len(retrieved_sources)
        if retrieved_sources else 0
    )

    # Recall@K
    recall = (
        len(set(relevant_retrieved)) / len(relevant_sources)
        if relevant_sources else 0
    )

    # Reciprocal Rank
    reciprocal_rank = 0

    for rank, source in enumerate(retrieved_sources, start=1):

        if source in relevant_sources:
            reciprocal_rank = 1 / rank
            break

    precision_scores.append(precision)
    recall_scores.append(recall)
    mrr_scores.append(reciprocal_rank)

    print("\n" + "=" * 65)
    print("QUESTION:", question)
    print("RETRIEVED:", retrieved_sources)
    print("RELEVANT:", list(relevant_sources))

    print("PRECISION@3:", round(precision, 3))
    print("RECALL@3:", round(recall, 3))
    print("RECIPROCAL RANK:", round(reciprocal_rank, 3))


# Calculate average metrics
print("\n" + "=" * 65)
print("OVERALL RETRIEVAL EVALUATION")
print("=" * 65)

print(
    "MEAN PRECISION@3:",
    round(sum(precision_scores) / len(precision_scores), 3)
)

print(
    "MEAN RECALL@3:",
    round(sum(recall_scores) / len(recall_scores), 3)
)

print(
    "MEAN RECIPROCAL RANK:",
    round(sum(mrr_scores) / len(mrr_scores), 3)
)

print("\nRETRIEVAL EVALUATION COMPLETED")