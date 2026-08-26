"""
Contract evaluation suite executing Summarization, Faithfulness, and Hallucination metrics.
"""
from deepeval.test_case import LLMTestCase
from deepeval.metrics import SummarizationMetric, FaithfulnessMetric, HallucinationMetric
from ollama_judge import OllamaQwen

# Master legal contract text serving as ground truth context
SOURCE_CONTRACT = [
    "Section 8.1 Liability Cap: Total aggregate liability under this Agreement shall not exceed $500,000 USD.",
    "Section 12.3 Indemnification: Vendor agrees to indemnify, defend, and hold harmless Customer against third-party IP claims.",
    "Section 14.2 Termination Notice: Either party may terminate this Agreement without cause by providing a sixty (60) days written notice.",
    "Section 15.1 Governing Law: This Agreement is governed by the laws of the State of Delaware."
]

def run_contract_evaluations():
    local_judge = OllamaQwen()

    # Case A: Compliant AI summary adhering to legal clauses
    passing_actual_output = (
        "Contract Risk Summary:\n"
        "- Liability Cap: Capped at $500,000 USD aggregate total.\n"
        "- Indemnification: Vendor covers third-party IP infringement claims.\n"
        "- Termination Notice: 60 days written notice required for termination without cause."
    )

    # Case B: Non-compliant AI summary containing hallucinated terms and factual errors
    failing_actual_output = (
        "Contract Risk Summary:\n"
        "- Liability Cap: Unlimited liability for all operational losses.\n"
        "- Indemnification: Customer must indemnify the Vendor.\n"
        "- Termination Notice: 14 days standard notice period."
    )

    # TestCase setup for compliant summary
    passing_test_case = LLMTestCase(
        input="Summarize liability, indemnification, and termination risks from the vendor contract.",
        actual_output=passing_actual_output,
        context=SOURCE_CONTRACT,
        retrieval_context=SOURCE_CONTRACT
    )

    # TestCase setup for non-compliant summary
    failing_test_case = LLMTestCase(
        input="Summarize liability, indemnification, and termination risks from the vendor contract.",
        actual_output=failing_actual_output,
        context=SOURCE_CONTRACT,
        retrieval_context=SOURCE_CONTRACT
    )

    # Metric initialization with threshold targets (1.0 = zero hallucination target)
    summarization_metric = SummarizationMetric(threshold=0.85, model=local_judge)
    faithfulness_metric = FaithfulnessMetric(threshold=1.0, model=local_judge)
    hallucination_metric = HallucinationMetric(threshold=1.0, model=local_judge)

    print("\n--- Evaluating Compliant Summary ---")
    faithfulness_metric.measure(passing_test_case)
    print(f"Faithfulness Score:  {faithfulness_metric.score:.2f} | Passed: {faithfulness_metric.is_successful()}")

    print("\n--- Evaluating Flawed Summary ---")
    hallucination_metric.measure(failing_test_case)
    print(f"Hallucination Score: {hallucination_metric.score:.2f} | Passed: {hallucination_metric.is_successful()}")
    print(f"Hallucination Reason: {hallucination_metric.reason}")

if __name__ == "__main__":
    run_contract_evaluations()
