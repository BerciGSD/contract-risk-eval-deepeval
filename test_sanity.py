"""
Sanity check execution verifying local Ollama connection with DeepEval.
"""
from deepeval.test_case import LLMTestCase
from deepeval.metrics import AnswerRelevancyMetric
from ollama_judge import OllamaQwen

def verify_setup():
    print("⏳ Initializing local judge (qwen2.5:7b)...")
    local_judge = OllamaQwen()

    # Sample test case definition
    test_case = LLMTestCase(
        input="What is the notice period for contract termination?",
        actual_output="Either party may terminate this agreement by providing a 30-day written notice."
    )

    # Metric instantiation with local model judge
    metric = AnswerRelevancyMetric(threshold=0.7, model=local_judge)

    print("⏳ Running evaluation...")
    # Evaluation execution
    metric.measure(test_case)

    print(f"✅ Metric Score: {metric.score}")
    print(f"✅ Metric Reason: {metric.reason}")
    print(f"✅ Status: {'PASSED' if metric.is_successful() else 'FAILED'}")

if __name__ == "__main__":
    verify_setup()
