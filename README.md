# ⚖️ Legal Tech Contract Audit: AI Evaluation Suite with DeepEval

An automated AI Quality Assurance test suite designed to evaluate LLM-generated legal contract summaries against strict compliance, accuracy, and conciseness standards. Built using **DeepEval**, **Pytest**, and **Ollama (`qwen2.5:7b`)** running 100% locally at $0 cost.

---

# 🎯 User Story & QA Acceptance Criteria

## User Story
> **As a** corporate legal counsel,  
> **I want** an AI summarizer to condense lengthy vendor contracts into standardized risk notes (highlighting liability limits, indemnification, and termination terms),  
> **So that** I can audit contract risk quickly and accurately.

### QA Acceptance Criteria to DeepEval Mapping

| Traditional QA Metric | AI Quality Target | DeepEval Metric | Target Threshold |
| :--- | :--- | :--- | :--- |
| **Functional Completeness** | Key Information Retention | `SummarizationMetric` | Score >= 0.85 |
| **Accuracy / Zero Hallucination** | Zero Contradiction with Context | `FaithfulnessMetric` / `HallucinationMetric` | Score = 1.0 |
| **Non-Functional Requirement** | Conciseness & Legal Brevity | `GEval` (Custom Rubric) | Score >= 0.80 |

---

# 📌 Project Overview & Architecture

Corporate legal counsels rely on AI summarizers to extract key risk terms (liability limits, indemnification clauses, termination rules) from vendor agreements. Flawed or hallucinated summaries can lead to significant financial or compliance risks.

This test suite provides programmatic QA assertions for LLM outputs using **LLM-as-a-Judge** methodology:

* **Local Execution:** Uses Ollama running `qwen2.5:7b` as the custom evaluation model wrapper.
* **Deterministic Assertions:** Bridges DeepEval evaluation metrics into standard Pytest workflows via `assert_test()`.
* **Zero API Cost:** Fully offline test execution with zero third-party API dependencies.

---

# 🎯 QA Acceptance Criteria & DeepEval Mapping

| Traditional QA Metric | AI Quality Target | DeepEval Metric | Target Threshold |
| :--- | :--- | :--- | :--- |
| **Functional Completeness** | Key Information Retention | `SummarizationMetric` | Score >= 0.85 |
| **Accuracy / Zero Hallucination** | Zero Contradiction with Context | `FaithfulnessMetric` / `HallucinationMetric` | Score = 1.0 |
| **Non-Functional Requirement** | Conciseness & Legal Brevity | `GEval` (Custom Rubric) | Score >= 0.80 |

---

# 📂 Project Directory Structure

```text
contract-risk-eval-deepeval/
├── ollama_judge.py          # Custom DeepEval base model wrapper for local Ollama instance
├── test_sanity.py           # Connectivity verification script for local Qwen model judge
├── test_contract_metrics.py # Core single-turn metric evaluation script
├── test_geval_custom.py     # Custom G-Eval rubric evaluation script
├── test_suite_pytest.py     # Automated Pytest test suite with custom CPU timeout override
├── .gitignore               # Environment and cache exclusion rules
├── requirements.txt         # Project dependencies export
└── README.md                # Project documentation

```
# ⚡ Quickstart & Setup
## 1. Prerequisites

    Python: 3.10 or higher

    Ollama: Installed and running locally

    Model: Download the local evaluation model: ollama pull qwen2.5:7b
    

## 2. Environment Setup

Clone the repository and set up a Python virtual environment:
### Clone the repository
`git clone https://github.com/BerciGSD/contract-risk-eval-deepeval.git`

`cd contract-risk-eval-deepeval`

### Create and activate virtual environment
`python3 -m venv venv`

`source venv/bin/activate`

### Install dependencies
`pip install --upgrade pip`

`pip install deepeval pytest requests`


# 🧪 Test Execution
## Sanity Check Verification

To verify connectivity with your local `qwen2.5:7b` judge model:

`python test_sanity.py`

## Core Metric Evaluations

To execute contract summarization, faithfulness, and hallucination evaluations:

`python test_contract_metrics.py`

## Custom Rubric Evaluation (G-Eval)

To evaluate legal conciseness and conversational fluff detection:

`python test_geval_custom.py`


## Automated Pytest Suite (CLI Integration)

Run the automated test suite through DeepEval's test runner:

`deepeval test run test_suite_pytest.py`


# 📊 Sample Test Output

**============================== Test Results ==============================**

✔ test_compliant_contract_summary_faithfulness | **Metric: Faithfulness** | Score: 1.00 (Threshold: 0.85) | **PASSED**

✔ test_contract_summary_brevity_rubric          | **Metric: Legal Brevity** | Score: 1.00 (Threshold: 0.80) | **PASSED**

--------------------------------------------------------------------------
**Pass Rate: 100.0% | Passed: 2 | Failed: 0**