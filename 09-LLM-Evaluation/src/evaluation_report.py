
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


class EvaluationReport:
    """Aggregate evaluation metrics and generate benchmark reports."""

    def __init__(self, results: List[Dict[str, Any]]):
        if not isinstance(results, list):
            raise ValueError("Results must be a list.")

        if not results:
            raise ValueError("At least one result is required.")

        for index, result in enumerate(results):
            if not isinstance(result, dict):
                raise ValueError(
                    f"Result at index {index} must be a dictionary."
                )

        self.results = results

    @staticmethod
    def _numeric_values(results, metric):
        values = []

        for result in results:
            value = result.get(metric)

            if (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
            ):
                values.append(float(value))

        return values

    def generate_summary(self) -> Dict[str, Any]:
        """Calculate average, minimum, maximum and count per metric."""

        metric_names = sorted({
            key
            for result in self.results
            for key, value in result.items()
            if isinstance(value, (int, float))
            and not isinstance(value, bool)
        })

        metrics = {}

        for metric in metric_names:
            values = self._numeric_values(self.results, metric)

            if not values:
                continue

            metrics[metric] = {
                "average": round(sum(values) / len(values), 4),
                "minimum": round(min(values), 4),
                "maximum": round(max(values), 4),
                "count": len(values)
            }

        return {
            "total_records": len(self.results),
            "metrics": metrics
        }

    @staticmethod
    def compare_models(
        model_results: Dict[str, List[Dict[str, Any]]],
        metric: str = "overall_score"
    ) -> List[Dict[str, Any]]:
        """Compare models using the average value of a metric."""

        if not isinstance(model_results, dict) or not model_results:
            raise ValueError("Model results must be a non-empty dictionary.")

        if not isinstance(metric, str) or not metric.strip():
            raise ValueError("Metric must be a non-empty string.")

        comparison = []

        for model_name, results in model_results.items():
            if not isinstance(model_name, str) or not model_name.strip():
                raise ValueError("Model names must be non-empty strings.")

            if not isinstance(results, list) or not results:
                raise ValueError(
                    f"Results for model '{model_name}' must be a non-empty list."
                )

            if not all(isinstance(item, dict) for item in results):
                raise ValueError(
                    f"All results for model '{model_name}' must be dictionaries."
                )

            values = EvaluationReport._numeric_values(results, metric)

            if not values:
                raise ValueError(
                    f"No numeric values found for metric '{metric}' "
                    f"for model '{model_name}'."
                )

            comparison.append({
                "model": model_name,
                "metric": metric,
                "average_score": round(
                    sum(values) / len(values), 4
                ),
                "evaluation_count": len(values)
            })

        comparison.sort(
            key=lambda item: item["average_score"],
            reverse=True
        )

        for rank, item in enumerate(comparison, start=1):
            item["rank"] = rank

        return comparison

    def save_json(self, file_path: str) -> str:
        """Save the evaluation summary and raw results as JSON."""

        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        report = {
            "summary": self.generate_summary(),
            "results": self.results
        }

        with path.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, ensure_ascii=False)

        return str(path)

    def save_csv(self, file_path: str) -> str:
        """Export raw evaluation records to CSV."""

        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = sorted({
            key
            for result in self.results
            for key in result
        })

        with path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
                extrasaction="ignore"
            )
            writer.writeheader()
            writer.writerows(self.results)

        return str(path)
