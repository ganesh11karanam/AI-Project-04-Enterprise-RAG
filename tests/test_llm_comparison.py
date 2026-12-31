from app.retrieval.retrieval_service import RetrievalService
from app.llm.llm_service import LLMService


question = "Who approves leave requests?"

retrieval = RetrievalService(top_k=2)

documents = retrieval.search(question)

context = "\n".join(
    document["text"] for document in documents
)

prompt = f"""
You are an enterprise HR assistant.

Answer the question using only the supplied context.

If the answer is not available, say so.

CONTEXT:
{context}

QUESTION:
{question}

Provide a short and precise answer.
"""


models = [
    "qwen2.5:0.5b",
    "llama3:latest"
]


for model_name in models:

    print("\n" + "=" * 70)
    print("MODEL:", model_name)
    print("=" * 70)

    llm = LLMService(model=model_name)

    answer = llm.generate_response(prompt)

    print("\nANSWER:")
    print(answer)

print("\nMODEL COMPARISON COMPLETED")