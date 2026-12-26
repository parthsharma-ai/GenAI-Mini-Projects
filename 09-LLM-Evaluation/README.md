
# Project 9: LLM Evaluation

A comprehensive LLM evaluation toolkit built with Python, Hugging Face, Gemini and Streamlit. This project provides multiple approaches to evaluate generated responses, measure similarity, assess faithfulness and compare model performance.

## Features

- Evaluation dataset preparation and validation
- Exact match and text similarity metrics
- BLEU and ROUGE evaluation
- BERTScore evaluation
- Perplexity evaluation
- Semantic similarity using Sentence Transformers
- LLM-as-a-Judge using Google Gemini
- Faithfulness and hallucination evaluation
- Evaluation reports and model benchmarking
- Interactive Streamlit evaluation dashboard

## Project Structure

```text
09-LLM-Evaluation/
│
├── datasets/
│   └── evaluation_sample.jsonl
│
├── outputs/
├── reports/
│
├── src/
│   ├── __init__.py
│   ├── evaluation_dataset.py
│   ├── text_similarity.py
│   ├── bleu_rouge_evaluator.py
│   ├── bertscore_evaluator.py
│   ├── perplexity_evaluator.py
│   ├── semantic_similarity.py
│   ├── llm_judge.py
│   ├── faithfulness_evaluator.py
│   ├── evaluation_report.py
│   └── evaluation_dashboard.py
│
├── tests/
│   ├── test_module1.py
│   ├── test_module2.py
│   ├── test_module3.py
│   ├── test_module4.py
│   ├── test_module5.py
│   ├── test_module6.py
│   ├── test_module7.py
│   ├── test_module8.py
│   ├── test_module9.py
│   └── test_module10.py
│
├── .env.example
├── .gitignore
├── README.md
└── requirements.txt

```

## Technology Stack

- Python
- PyTorch
- Hugging Face Transformers
- Sentence Transformers
- Google Gemini API
- Scikit-learn
- NLTK
- ROUGE Score
- BERTScore
- Pandas
- Streamlit
- Matplotlib
- Seaborn
- Pytest

## Installation

Clone the repository:

```bash
git clone https://github.com/parthsharma-ai/GenAI-Mini-Projects.git
cd GenAI-Mini-Projects/09-LLM-Evaluation
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Configuration

Create a `.env` file in the project root.

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Never upload your actual API key to GitHub.

## Running the Dashboard

```bash
python -m streamlit run src/evaluation_dashboard.py
```

Upload a CSV or JSONL evaluation dataset.

The dashboard currently supports:
- Faithfulness evaluation
- Hallucination flagging
- Exact match
- Jaccard similarity
- Word precision and recall
- Evaluation visualizations
- JSON and CSV report downloads

Required dataset columns:

- `context`
- `response`

Optional columns:

- `reference`
- `question`

## Evaluation Modules

| Module | Description |
|---|---|
| 01 | Evaluation Dataset Preparation |
| 02 | Text Similarity Metrics |
| 03 | BLEU and ROUGE Metrics |
| 04 | BERTScore Evaluation |
| 05 | Perplexity Evaluation |
| 06 | Semantic Similarity Evaluation |
| 07 | LLM-as-a-Judge |
| 08 | Hallucination and Faithfulness Evaluation |
| 09 | Evaluation Reports and Benchmarking |
| 10 | Streamlit Evaluation Dashboard |

## Testing

Run the complete test suite:

```bash
python -m pytest -v
```

## Important Evaluation Notes

The faithfulness and hallucination evaluator uses lexical overlap with basic number and location conflict checks. It is a lightweight heuristic and does not guarantee factual verification.

BERTScore, semantic similarity, BLEU, ROUGE, perplexity and Gemini judging are implemented as separate evaluation modules. The current Streamlit dashboard displays its implemented faithfulness and lexical comparison metrics.

## Future Improvements

- Integrate every evaluation module into the dashboard.
- Add multi-model benchmarking through a unified interface.
- Add advanced semantic hallucination detection.
- Add automated evaluation history and experiment tracking.
- Support additional LLM providers.

## Author

Parth Sharma

GenAI Mini Projects Portfolio

GitHub: https://github.com/parthsharma-ai

---

**Project 9 of 10 — GenAI Mini Projects Portfolio**
