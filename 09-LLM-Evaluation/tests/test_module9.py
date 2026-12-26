
import csv
import json

import pytest

from src.evaluation_report import EvaluationReport


@pytest.fixture
def sample_results():
    return [
        {
            "accuracy": 8.0,
            "relevance": 9.0,
            "overall_score": 8.5
        },
        {
            "accuracy": 9.0,
            "relevance": 8.0,
            "overall_score": 8.5
        },
        {
            "accuracy": 7.0,
            "relevance": 8.0,
            "overall_score": 7.5
        }
    ]


@pytest.fixture
def report(sample_results):
    return EvaluationReport(sample_results)


def test_initialization(report, sample_results):
    assert report.results == sample_results


def test_reject_non_list_results():
    with pytest.raises(ValueError):
        EvaluationReport("invalid")


def test_reject_empty_results():
    with pytest.raises(ValueError):
        EvaluationReport([])


@pytest.mark.parametrize(
    "invalid_result",
    ["text", 10, None, [1, 2]]
)
def test_reject_non_dictionary_records(invalid_result):
    with pytest.raises(ValueError):
        EvaluationReport([invalid_result])


def test_generate_summary_record_count(report):
    summary = report.generate_summary()

    assert summary["total_records"] == 3


def test_generate_summary_metric_names(report):
    summary = report.generate_summary()

    assert "accuracy" in summary["metrics"]
    assert "relevance" in summary["metrics"]
    assert "overall_score" in summary["metrics"]


def test_generate_summary_average(report):
    summary = report.generate_summary()

    assert summary["metrics"]["accuracy"]["average"] == 8.0
    assert summary["metrics"]["overall_score"]["average"] == 8.1667


def test_generate_summary_minimum_and_maximum(report):
    summary = report.generate_summary()

    assert summary["metrics"]["accuracy"]["minimum"] == 7.0
    assert summary["metrics"]["accuracy"]["maximum"] == 9.0


def test_generate_summary_metric_count(report):
    summary = report.generate_summary()

    assert summary["metrics"]["accuracy"]["count"] == 3


def test_summary_ignores_non_numeric_values():
    report = EvaluationReport([
        {"accuracy": 8, "reasoning": "Good"},
        {"accuracy": 6, "reasoning": "Average"}
    ])

    summary = report.generate_summary()

    assert summary["metrics"]["accuracy"]["average"] == 7.0
    assert "reasoning" not in summary["metrics"]


def test_summary_handles_missing_metric_values():
    report = EvaluationReport([
        {"accuracy": 8},
        {"relevance": 9}
    ])

    summary = report.generate_summary()

    assert summary["metrics"]["accuracy"]["count"] == 1
    assert summary["metrics"]["relevance"]["count"] == 1


def test_compare_models_ranking():
    models = {
        "Model A": [
            {"overall_score": 8},
            {"overall_score": 9}
        ],
        "Model B": [
            {"overall_score": 7},
            {"overall_score": 8}
        ]
    }

    comparison = EvaluationReport.compare_models(models)

    assert comparison[0]["model"] == "Model A"
    assert comparison[0]["rank"] == 1
    assert comparison[1]["model"] == "Model B"
    assert comparison[1]["rank"] == 2


def test_compare_models_average_score():
    models = {
        "Model A": [
            {"overall_score": 8},
            {"overall_score": 10}
        ]
    }

    comparison = EvaluationReport.compare_models(models)

    assert comparison[0]["average_score"] == 9.0


def test_compare_models_custom_metric():
    models = {
        "Model A": [
            {"accuracy": 8},
            {"accuracy": 10}
        ]
    }

    comparison = EvaluationReport.compare_models(
        models,
        metric="accuracy"
    )

    assert comparison[0]["metric"] == "accuracy"
    assert comparison[0]["average_score"] == 9.0


def test_compare_models_reject_empty_dictionary():
    with pytest.raises(ValueError):
        EvaluationReport.compare_models({})


def test_compare_models_reject_empty_model_results():
    with pytest.raises(ValueError):
        EvaluationReport.compare_models({"Model A": []})


def test_compare_models_reject_missing_metric():
    with pytest.raises(ValueError):
        EvaluationReport.compare_models({
            "Model A": [{"accuracy": 8}]
        })


def test_compare_models_reject_invalid_metric():
    with pytest.raises(ValueError):
        EvaluationReport.compare_models(
            {"Model A": [{"accuracy": 8}]},
            metric=""
        )


def test_save_json(report, tmp_path):
    file_path = tmp_path / "reports" / "evaluation.json"

    saved_path = report.save_json(str(file_path))

    assert file_path.exists()
    assert saved_path == str(file_path)

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    assert data["summary"]["total_records"] == 3
    assert len(data["results"]) == 3


def test_save_csv(report, tmp_path):
    file_path = tmp_path / "reports" / "evaluation.csv"

    saved_path = report.save_csv(str(file_path))

    assert file_path.exists()
    assert saved_path == str(file_path)

    with file_path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == 3
    assert "accuracy" in rows[0]
    assert "overall_score" in rows[0]


def test_save_json_preserves_unicode(tmp_path):
    report = EvaluationReport([
        {"reasoning": "Réponse correcte", "score": 9}
    ])

    file_path = tmp_path / "unicode.json"
    report.save_json(str(file_path))

    content = file_path.read_text(encoding="utf-8")

    assert "Réponse correcte" in content


def test_save_csv_creates_parent_directories(report, tmp_path):
    file_path = tmp_path / "nested" / "folder" / "report.csv"

    report.save_csv(str(file_path))

    assert file_path.exists()
