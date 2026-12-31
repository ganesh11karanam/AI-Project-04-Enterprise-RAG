import ollama


class LLMService:

    def __init__(self, model="qwen2.5:0.5b"):
        self.model = model

    def generate_response(self, prompt):
        """
        Send a prompt to the local Ollama LLM
        and return the generated response.
        """

        response = ollama.chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response["message"]["content"]