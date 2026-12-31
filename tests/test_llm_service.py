from app.llm.llm_service import LLMService


llm = LLMService()

prompt = """
Explain enterprise document management in simple words.
Give three important points.
"""

print("\nLLM MODEL:", llm.model)
print("\nPROMPT:", prompt)

response = llm.generate_response(prompt)

print("\nGENERATED RESPONSE:")
print(response)

assert response.strip(), "LLM returned an empty response"

print("\nLLM VALIDATION: PASSED")