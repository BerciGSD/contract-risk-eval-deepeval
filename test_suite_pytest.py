"""
Pytest integration test suite for automated contract evaluation assertions.
Execution command: deepeval test run test_suite_pytest.py
"""
import os

# Timeout override configuration for local CPU execution environments (600 seconds)
os.environ["DEEPEVAL_PER_TASK_TIMEOUT_SECONDS_OVERRIDE"] = "600"

import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.metrics import FaithfulnessMetric, GEval
from ollama_judge import OllamaQwen

# Contract context fixture
SOURCE_CONTRACT = [
    "Section 8.1 Liability Cap: Total aggregate liability under this Agreement shall not exceed $500,000 USD.",
    "Section 12.3 Indemnification: Vendor agrees to indemnify, defend, and hold harmless Customer against third-party IP claims.",
    "Section 14.2 Termination Notice: Either party may terminate this Agreement without cause by providing a sixty (60) days written notice."
]

@pytest.fixture
def local_judge():
    """Local Ollama model judge fixture instance."""
    return OllamaQwen()

def test_compliant_contract_summary_faithfulness(local_judge):
    """Assertion testing faithful extraction of contract terms."""
    passing_output = (
        "Contract Risk Summary:\n"
        "- Liability Cap: Total aggregate liability shall not exceed $500,000 USD.\n"
        "- Indemnification: Vendor agrees to indemnify, defend, and hold harmless against third-party IP claims.\n"
        "- Termination Notice: Either party may terminate without cause by providing a 60 days written notice."
    )

    test_case = LLMTestCase(
        input="Summarize liability, indemnification, and termination risks.",
        actual_output=passing_output,
        retrieval_context=SOURCE_CONTRACT
    )

    metric = FaithfulnessMetric(threshold=0.85, model=local_judge)
    assert_test(test_case, [metric])

def test_contract_summary_brevity_rubric(local_judge):
    """Assertion testing directness and absence of conversational fluff."""
    passing_output = (
        "- Liability Cap: Capped at $500,000 USD.\n"
        "- Indemnification: Vendor defends IP claims.\n"
        "- Termination: 60 days written notice."
    )

    test_case = LLMTestCase(
        input="Provide a concise legal summary.",
        actual_output=passing_output,
        context=SOURCE_CONTRACT
    )

    metric = GEval(
        name="Legal Conciseness",
        criteria="Evaluate directness and total absence of polite or conversational fluff.",
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        threshold=0.80,
        model=local_judge
    )

    assert_test(test_case, [metric])
