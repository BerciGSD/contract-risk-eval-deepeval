"""
Custom LLM-as-a-Judge wrapper connecting DeepEval to local Ollama.
Model: qwen2.5:7b
Cost: $0.00
"""
import requests
from deepeval.models.base_model import DeepEvalBaseLLM

class OllamaQwen(DeepEvalBaseLLM):
    def __init__(self, model_name: str = "qwen2.5:7b", base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url

    def load_model(self):
        return self.model_name

    def generate(self, prompt: str) -> str:
        """Synchronous text generation call to local Ollama API."""
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.model_name, "prompt": prompt, "stream": False},
            timeout=120
        )
        if response.status_code == 200:
            return response.json().get("response", "")
        raise RuntimeError(f"Ollama API call failed: {response.status_code} - {response.text}")

    async def a_generate(self, prompt: str) -> str:
        """Asynchronous wrapper for DeepEval async evaluation pipelines."""
        return self.generate(prompt)

    def get_model_name(self) -> str:
        return self.model_name