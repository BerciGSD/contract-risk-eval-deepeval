"""
Custom rubric evaluation using G-Eval for domain-specific contract risk testing.
"""
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import GEval
from ollama_judge import OllamaQwen

# Master contract context definition
SOURCE_CONTRACT = [
    "Section 8.1 Liability Cap: Total aggregate liability under this Agreement shall not exceed $500,000 USD.",
    "Section 12.3 Indemnification: Vendor agrees to indemnify, defend, and hold harmless Customer against third-party IP claims.",
    "Section 14.2 Termination Notice: Either party may terminate this Agreement without cause by providing a sixty (60) days written notice."
]

def test_custom_legal_risk_geval():
    local_judge = OllamaQwen()

    # Output containing polite conversational fluff
    fluff_actual_output = (
        "Hello! Sure, I would be happy to help you with that! Here is a summary of the contract risks:\n"
        "1. Liability is capped at $500,000.\n"
        "2. The vendor handles IP claims.\n"
        "3. You need 60 days notice to cancel. Hope this helps your audit!"
    )

    test_case = LLMTestCase(
        input="Provide a concise legal risk summary of liability, indemnification, and termination terms.",
        actual_output=fluff_actual_output,
        context=SOURCE_CONTRACT
    )

    # G-Eval custom metric definition for legal conciseness
    legal_brevity_metric = GEval(
        name="Legal Risk Brevity & Directness",
        criteria="Evaluate whether the contract summary is direct, bulleted, and completely free of conversational fluff, greetings, or pleasantries.",
        evaluation_steps=[
            "Assessment of introductory or concluding pleasantries (e.g., 'Hello', 'Hope this helps').",
            "Heavy point deduction if conversational filler is present.",
            "Verification of direct statement of key legal terms in bulleted or numbered form.",
            "Verification that legal terms remain uncompromised."
        ],
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        threshold=0.80,
        model=local_judge
    )

    print("\n--- Running G-Eval Custom Legal Brevity Metric ---")
    legal_brevity_metric.measure(test_case)
    print(f"G-Eval Score: {legal_brevity_metric.score:.2f}")
    print(f"Status: {'PASSED' if legal_brevity_metric.is_successful() else 'FAILED'}")
    print(f"G-Eval Reason: {legal_brevity_metric.reason}")

if __name__ == "__main__":
    test_custom_legal_risk_geval()