

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import streamlit as st

# Support both Streamlit execution and pytest package imports.
try:
    from .evaluation_report import EvaluationReport
    from .faithfulness_evaluator import FaithfulnessEvaluator
except ImportError:
    from evaluation_report import EvaluationReport
    from faithfulness_evaluator import FaithfulnessEvaluator

def load_dataset(uploaded_file) -> pd.DataFrame:
    """Load an uploaded CSV or JSONL evaluation dataset."""

    filename = uploaded_file.name.lower()

    if filename.endswith(".csv"):
        dataframe = pd.read_csv(uploaded_file)

    elif filename.endswith(".jsonl"):
        records = [
            json.loads(line)
            for line in uploaded_file.getvalue().decode("utf-8").splitlines()
            if line.strip()
        ]
        dataframe = pd.DataFrame(records)

    else:
        raise ValueError("Only CSV and JSONL files are supported.")

    if dataframe.empty:
        raise ValueError("The uploaded dataset is empty.")

    return dataframe


def validate_dataset(dataframe: pd.DataFrame) -> None:
    """Validate required dataset columns."""

    required_columns = {"context", "response"}
    missing = required_columns - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {', '.join(sorted(missing))}"
        )

    for column in required_columns:
        if dataframe[column].isna().any():
            raise ValueError(
                f"Column '{column}' contains empty values."
            )

        if not dataframe[column].map(
            lambda value: isinstance(value, str) and bool(value.strip())
        ).all():
            raise ValueError(
                f"Column '{column}' must contain non-empty text."
            )


def calculate_text_metrics(reference: str, response: str) -> Dict[str, float]:
    """Calculate simple lexical comparison metrics."""

    reference_words = reference.lower().split()
    response_words = response.lower().split()

    reference_set = set(reference_words)
    response_set = set(response_words)

    intersection = reference_set.intersection(response_set)
    union = reference_set.union(response_set)

    exact_match = float(
        " ".join(reference_words) == " ".join(response_words)
    )

    jaccard = (
        len(intersection) / len(union)
        if union else 0.0
    )

    precision = (
        len(intersection) / len(response_set)
        if response_set else 0.0
    )

    recall = (
        len(intersection) / len(reference_set)
        if reference_set else 0.0
    )

    return {
        "exact_match": round(exact_match, 4),
        "jaccard_similarity": round(jaccard, 4),
        "word_precision": round(precision, 4),
        "word_recall": round(recall, 4)
    }


def evaluate_dataset(
    dataframe: pd.DataFrame,
    threshold: float = 0.5
) -> List[Dict[str, Any]]:
    """Evaluate faithfulness and available reference-based metrics."""

    validate_dataset(dataframe)

    evaluator = FaithfulnessEvaluator(threshold=threshold)
    results = []

    for index, row in dataframe.iterrows():
        faithfulness = evaluator.evaluate(
            context=row["context"],
            response=row["response"]
        )

        result = {
            "record_id": int(index) + 1,
            "faithfulness_score": faithfulness["faithfulness_score"],
            "hallucination_score": faithfulness["hallucination_score"],
            "hallucination_detected": faithfulness["hallucination_detected"],
            "unsupported_sentences": " | ".join(
                faithfulness["unsupported_sentences"]
            )
        }

        reference = row.get("reference")

        if isinstance(reference, str) and reference.strip():
            result.update(
                calculate_text_metrics(reference, row["response"])
            )

        results.append(result)

    return results


def run_dashboard() -> None:
    """Launch the Streamlit evaluation dashboard."""

    st.set_page_config(
        page_title="LLM Evaluation Dashboard",
        page_icon="📊",
        layout="wide"
    )

    st.title("LLM Evaluation Dashboard")
    st.caption(
        "Evaluate response quality, faithfulness and potential hallucinations."
    )

    uploaded_file = st.file_uploader(
        "Upload an evaluation dataset",
        type=["csv", "jsonl"]
    )

    threshold = st.slider(
        "Faithfulness threshold",
        min_value=0.1,
        max_value=1.0,
        value=0.5,
        step=0.05
    )

    if uploaded_file is None:
        st.info(
            "Upload a CSV or JSONL file containing context and response columns."
        )
        return

    try:
        dataframe = load_dataset(uploaded_file)
        validate_dataset(dataframe)

        st.subheader("Dataset Preview")
        st.dataframe(dataframe, use_container_width=True)

        if st.button("Run Evaluation", type="primary"):
            with st.spinner("Evaluating responses..."):
                results = evaluate_dataset(dataframe, threshold)

            st.session_state["evaluation_results"] = results

    except Exception as error:
        st.error(str(error))
        return

    results = st.session_state.get("evaluation_results")

    if not results:
        return

    st.divider()
    st.subheader("Evaluation Overview")

    report = EvaluationReport(results)
    summary = report.generate_summary()

    metric_columns = st.columns(4)

    metric_columns[0].metric(
        "Total Records",
        summary["total_records"]
    )

    faithfulness_values = [
        item["faithfulness_score"] for item in results
    ]

    hallucination_values = [
        item["hallucination_score"] for item in results
    ]

    average_faithfulness = sum(faithfulness_values) / len(results)
    average_hallucination = sum(hallucination_values) / len(results)

    metric_columns[1].metric(
        "Avg. Faithfulness",
        f"{average_faithfulness:.2%}"
    )

    metric_columns[2].metric(
        "Avg. Hallucination",
        f"{average_hallucination:.2%}"
    )

    metric_columns[3].metric(
        "Flagged Records",
        sum(item["hallucination_detected"] for item in results)
    )

    st.subheader("Metric Visualization")

    chart_data = pd.DataFrame({
        "Record": [item["record_id"] for item in results],
        "Faithfulness": faithfulness_values,
        "Hallucination": hallucination_values
    }).set_index("Record")

    st.line_chart(chart_data)

    st.subheader("Detailed Evaluation Results")
    results_dataframe = pd.DataFrame(results)
    st.dataframe(results_dataframe, use_container_width=True)

    st.subheader("Export Reports")

    export_col1, export_col2 = st.columns(2)

    json_data = json.dumps(
        {
            "summary": summary,
            "results": results
        },
        indent=4
    )

    export_col1.download_button(
        "Download JSON Report",
        data=json_data,
        file_name="evaluation_report.json",
        mime="application/json"
    )

    csv_data = results_dataframe.to_csv(index=False)

    export_col2.download_button(
        "Download CSV Report",
        data=csv_data,
        file_name="evaluation_report.csv",
        mime="text/csv"
    )


if __name__ == "__main__":
    run_dashboard()
