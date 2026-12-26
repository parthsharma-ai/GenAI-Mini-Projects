
# Project 08: LLM Fine-Tuning

A mini-project demonstrating Parameter-Efficient Fine-Tuning (PEFT) of a pretrained Large Language Model using LoRA (Low-Rank Adaptation).

## Overview

This project implements a complete LLM fine-tuning workflow using Hugging Face Transformers and PEFT.

It includes dataset preparation, tokenization, pretrained model loading, LoRA configuration, model training, evaluation, comparison, and text generation through a Streamlit interface.

## Features

- Dataset loading from JSONL and CSV files
- Dataset cleaning and train-validation splitting
- Hugging Face tokenization pipeline
- Pretrained causal language model loading
- Configurable training parameters
- LoRA-based parameter-efficient fine-tuning
- Training and validation pipeline
- Model evaluation using loss and perplexity
- Base model versus fine-tuned model comparison
- Model adapter saving and inference
- Interactive Streamlit application

## Project Structure

```text
08-LLM-Fine-Tuning/
│
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
├── datasets/
│   └── train.jsonl
│
├── src/
│   ├── __init__.py
│   ├── dataset_preprocessor.py
│   ├── tokenization_pipeline.py
│   ├── base_model_loader.py
│   ├── training_config.py
│   ├── lora_finetuner.py
│   ├── training_pipeline.py
│   ├── model_evaluator.py
│   ├── model_comparator.py
│   ├── model_inference.py
│   └── fine_tuning_application.py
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
├── models/
├── outputs/
└── .venv/
```

## Tech Stack

- Python
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- PEFT
- LoRA
- Accelerate
- Scikit-learn
- Streamlit
- Pytest

## Installation

Clone the repository and navigate to the project directory.

```bash
git clone https://github.com/parthsharma-ai/GenAI-Mini-Projects.git
cd GenAI-Mini-Projects/08-LLM-Fine-Tuning
```

Create and activate a virtual environment.

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies.

```bash
pip install -r requirements.txt
```

## Dataset Format

The project supports JSONL and CSV datasets.

Example JSONL record:

```json
{
  "instruction": "What is machine learning?",
  "input": "",
  "output": "Machine learning is a subset of artificial intelligence that enables computers to learn patterns from data."
}
```

## Running the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

The application provides an interface to:

1. Upload and prepare a dataset.
2. Load a pretrained model.
3. Evaluate the base model.
4. Configure and apply LoRA.
5. Fine-tune the model.
6. Evaluate and compare model performance.
7. Generate text using the fine-tuned model.

## Running Tests

Run the complete test suite:

```bash
python -m pytest tests/ -v
```

## Fine-Tuning Method

This project uses LoRA to fine-tune selected model layers while keeping most pretrained parameters frozen.

The trained adapter is saved separately from the original pretrained model, reducing the amount of additional storage required.

## Model and Training Outputs

Generated outputs are stored locally in the `outputs/` directory.

Typical artifacts include:

- LoRA adapter configuration
- LoRA adapter weights
- Tokenizer files
- Training metrics
- Model comparison report
- Training checkpoints

Model weights, checkpoints, datasets, and virtual environments are excluded from Git where configured.

## Learning Outcomes

- Understanding pretrained causal language models
- Preparing datasets for language model training
- Using Hugging Face Transformers
- Understanding Parameter-Efficient Fine-Tuning
- Applying LoRA adapters
- Evaluating language models
- Comparing pretrained and fine-tuned models
- Building an interactive fine-tuning application

## Project Status

Completed as a practical mini-project demonstrating the LLM fine-tuning workflow.

The project is intended for learning and experimentation, not as a production-grade conversational AI system.
