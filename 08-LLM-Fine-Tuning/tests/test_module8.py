
import json

import pytest

from src.model_comparator import ModelComparator


@pytest.fixture
def metrics():
    return {
        "base_metrics": {
            "eval_loss": 2.0,
            "perplexity": 7.39,
            "total_parameters": 1000000,
            "trainable_parameters": 1000000
        },
        "finetuned_metrics": {
            "eval_loss": 1.5,
            "perplexity": 4.48,
            "total_parameters": 1000000,
            "trainable_parameters": 10000
        }
    }


def create_comparator(metrics):
    return ModelComparator(**metrics)


def test_initialization(metrics):
    comparator = create_comparator(metrics)

    assert comparator.base_metrics == metrics["base_metrics"]
    assert comparator.finetuned_metrics == metrics["finetuned_metrics"]
    assert comparator.comparison is None


def test_invalid_base_metrics_type(metrics):
    metrics["base_metrics"] = []

    with pytest.raises(ValueError, match="base_metrics"):
        create_comparator(metrics)


def test_invalid_finetuned_metrics_type(metrics):
    metrics["finetuned_metrics"] = None

    with pytest.raises(ValueError, match="finetuned_metrics"):
        create_comparator(metrics)


@pytest.mark.parametrize(
    "key",
    ["eval_loss", "perplexity"]
)
def test_missing_base_metric(metrics, key):
    del metrics["base_metrics"][key]

    with pytest.raises(ValueError, match=key):
        create_comparator(metrics)


@pytest.mark.parametrize(
    "key",
    ["eval_loss", "perplexity"]
)
def test_missing_finetuned_metric(metrics, key):
    del metrics["finetuned_metrics"][key]

    with pytest.raises(ValueError, match=key):
        create_comparator(metrics)


@pytest.mark.parametrize(
    "value",
    ["invalid", None, True]
)
def test_non_numeric_metric(metrics, value):
    metrics["base_metrics"]["eval_loss"] = value

    with pytest.raises(ValueError, match="numeric"):
        create_comparator(metrics)


@pytest.mark.parametrize(
    "value",
    [-1, -0.5]
)
def test_negative_metric(metrics, value):
    metrics["base_metrics"]["eval_loss"] = value

    with pytest.raises(ValueError, match="negative"):
        create_comparator(metrics)


def test_compare_returns_dictionary(metrics):
    comparator = create_comparator(metrics)

    result = comparator.compare()

    assert isinstance(result, dict)


def test_loss_improvement(metrics):
    comparator = create_comparator(metrics)

    result = comparator.compare()

    assert result["improvements"]["loss_improvement_percent"] == 25.0


def test_perplexity_improvement(metrics):
    comparator = create_comparator(metrics)

    result = comparator.compare()

    assert result["improvements"]["perplexity_improvement_percent"] == pytest.approx(
        39.38, abs=0.01
    )


def test_finetuned_model_verdict(metrics):
    comparator = create_comparator(metrics)

    result = comparator.compare()

    assert result["verdict"] == "Fine-tuned model performs better."


def test_base_model_verdict(metrics):
    metrics["finetuned_metrics"]["eval_loss"] = 3.0
    comparator = create_comparator(metrics)

    result = comparator.compare()

    assert result["verdict"] == "Base model performs better."


def test_equal_model_verdict(metrics):
    metrics["finetuned_metrics"]["eval_loss"] = 2.0
    comparator = create_comparator(metrics)

    result = comparator.compare()

    assert result["verdict"] == "Both models have equal evaluation loss."


def test_parameter_efficiency(metrics):
    comparator = create_comparator(metrics)

    result = comparator.compare()

    assert result["parameter_efficiency"]["base_trainable_percent"] == 100.0
    assert result["parameter_efficiency"]["finetuned_trainable_percent"] == 1.0


def test_missing_parameter_counts(metrics):
    del metrics["base_metrics"]["total_parameters"]

    comparator = create_comparator(metrics)
    result = comparator.compare()

    assert result["parameter_efficiency"]["base_trainable_percent"] is None


def test_zero_base_metric_improvement(metrics):
    metrics["base_metrics"]["eval_loss"] = 0
    metrics["finetuned_metrics"]["eval_loss"] = 0

    comparator = create_comparator(metrics)
    result = comparator.compare()

    assert result["improvements"]["loss_improvement_percent"] == 0.0


def test_zero_base_metric_with_nonzero_finetuned(metrics):
    metrics["base_metrics"]["eval_loss"] = 0

    comparator = create_comparator(metrics)
    result = comparator.compare()

    assert result["improvements"]["loss_improvement_percent"] is None


def test_get_comparison_before_compare(metrics):
    comparator = create_comparator(metrics)

    assert comparator.get_comparison() is None


def test_get_comparison_after_compare(metrics):
    comparator = create_comparator(metrics)

    comparator.compare()

    assert comparator.get_comparison()["verdict"] == (
        "Fine-tuned model performs better."
    )


def test_save_report(metrics, tmp_path):
    comparator = create_comparator(metrics)

    output_path = tmp_path / "reports" / "comparison.json"

    saved_path = comparator.save_report(str(output_path))

    assert output_path.exists()
    assert saved_path == str(output_path)

    with output_path.open("r", encoding="utf-8") as file:
        report = json.load(file)

    assert report["verdict"] == "Fine-tuned model performs better."


def test_save_report_auto_compares(metrics, tmp_path):
    comparator = create_comparator(metrics)

    output_path = tmp_path / "comparison.json"

    comparator.save_report(str(output_path))

    assert comparator.comparison is not None
    assert output_path.exists()


def test_save_report_invalid_path(metrics):
    comparator = create_comparator(metrics)

    with pytest.raises(ValueError, match="output_path"):
        comparator.save_report("")


def test_original_metrics_are_not_modified(metrics):
    original_base = metrics["base_metrics"].copy()
    original_tuned = metrics["finetuned_metrics"].copy()

    comparator = create_comparator(metrics)
    comparator.compare()

    assert comparator.base_metrics == original_base
    assert comparator.finetuned_metrics == original_tuned
