
import math

import pytest
import torch

from types import SimpleNamespace

from src.model_evaluator import ModelEvaluator


class FakeTokenizer:
    pass


class FakeModel:
    def __init__(self, loss=0.5):
        self.loss = loss
        self.training = True
        self.device = None
        self.call_count = 0

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.training = False
        return self

    def train(self):
        self.training = True
        return self

    def __call__(self, **kwargs):
        self.call_count += 1
        return SimpleNamespace(
            loss=torch.tensor(self.loss, dtype=torch.float32)
        )


class FakeCollator:
    def __call__(self, records):
        input_ids = torch.tensor(
            [record["input_ids"] for record in records],
            dtype=torch.long
        )

        attention_mask = torch.ones_like(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": input_ids.clone()
        }


@pytest.fixture
def components():
    return {
        "model": FakeModel(),
        "tokenizer": FakeTokenizer(),
        "eval_dataset": [
            {"input_ids": [1, 2, 3]},
            {"input_ids": [4, 5, 6]},
            {"input_ids": [7, 8, 9]},
            {"input_ids": [10, 11, 12]}
        ],
        "batch_size": 2,
        "device": "cpu",
        "data_collator": FakeCollator()
    }


def create_evaluator(components):
    return ModelEvaluator(**components)


def test_initialization(components):
    evaluator = create_evaluator(components)

    assert evaluator.model is components["model"]
    assert evaluator.tokenizer is components["tokenizer"]
    assert evaluator.batch_size == 2
    assert evaluator.evaluation_metrics is None


def test_missing_model(components):
    components["model"] = None

    with pytest.raises(ValueError, match="model"):
        create_evaluator(components)


def test_missing_tokenizer(components):
    components["tokenizer"] = None

    with pytest.raises(ValueError, match="tokenizer"):
        create_evaluator(components)


def test_missing_evaluation_dataset(components):
    components["eval_dataset"] = None

    with pytest.raises(ValueError, match="evaluation dataset"):
        create_evaluator(components)


def test_empty_evaluation_dataset(components):
    components["eval_dataset"] = []

    with pytest.raises(ValueError, match="must not be empty"):
        create_evaluator(components)


@pytest.mark.parametrize("batch_size", [0, -1])
def test_invalid_batch_size(components, batch_size):
    components["batch_size"] = batch_size

    with pytest.raises(ValueError, match="batch_size"):
        create_evaluator(components)


def test_non_integer_batch_size(components):
    components["batch_size"] = 2.5

    with pytest.raises(ValueError, match="batch_size"):
        create_evaluator(components)


def test_evaluate_returns_metrics(components):
    evaluator = create_evaluator(components)

    metrics = evaluator.evaluate()

    assert "eval_loss" in metrics
    assert "perplexity" in metrics
    assert "num_samples" in metrics
    assert "num_tokens" in metrics
    assert "num_batches" in metrics
    assert "evaluation_time_seconds" in metrics


def test_evaluation_loss(components):
    evaluator = create_evaluator(components)

    metrics = evaluator.evaluate()

    assert metrics["eval_loss"] == pytest.approx(0.5)


def test_perplexity_calculation(components):
    evaluator = create_evaluator(components)

    metrics = evaluator.evaluate()

    assert metrics["perplexity"] == pytest.approx(math.exp(0.5))


def test_sample_count(components):
    evaluator = create_evaluator(components)

    metrics = evaluator.evaluate()

    assert metrics["num_samples"] == 4


def test_token_count(components):
    evaluator = create_evaluator(components)

    metrics = evaluator.evaluate()

    assert metrics["num_tokens"] == 12


def test_batch_count(components):
    evaluator = create_evaluator(components)

    metrics = evaluator.evaluate()

    assert metrics["num_batches"] == 2


def test_model_is_called_for_each_batch(components):
    evaluator = create_evaluator(components)

    evaluator.evaluate()

    assert components["model"].call_count == 2


def test_model_moves_to_device(components):
    evaluator = create_evaluator(components)

    evaluator.evaluate()

    assert components["model"].device == torch.device("cpu")


def test_model_returns_to_training_mode(components):
    evaluator = create_evaluator(components)

    evaluator.evaluate()

    assert components["model"].training is True


def test_model_stays_in_eval_mode_if_initially_not_training(components):
    components["model"].training = False
    evaluator = create_evaluator(components)

    evaluator.evaluate()

    assert components["model"].training is False


def test_get_metrics_before_evaluation(components):
    evaluator = create_evaluator(components)

    assert evaluator.get_metrics() is None


def test_get_metrics_after_evaluation(components):
    evaluator = create_evaluator(components)

    evaluator.evaluate()
    metrics = evaluator.get_metrics()

    assert metrics["eval_loss"] == pytest.approx(0.5)
    assert metrics["num_samples"] == 4


def test_get_metrics_returns_copy(components):
    evaluator = create_evaluator(components)

    evaluator.evaluate()
    metrics = evaluator.get_metrics()
    metrics["eval_loss"] = 100

    assert evaluator.get_metrics()["eval_loss"] == pytest.approx(0.5)


def test_non_finite_loss_raises_error(components):
    components["model"].loss = float("nan")
    evaluator = create_evaluator(components)

    with pytest.raises(ValueError, match="non-finite"):
        evaluator.evaluate()


def test_missing_input_ids_raises_error(components):
    components["data_collator"] = lambda records: {
        "attention_mask": torch.ones((len(records), 3))
    }

    evaluator = create_evaluator(components)

    with pytest.raises(ValueError, match="input_ids"):
        evaluator.evaluate()


def test_no_valid_tokens_raises_error(components):
    components["data_collator"] = lambda records: {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "labels": torch.tensor([[-100, -100, -100]])
    }

    evaluator = create_evaluator(components)

    with pytest.raises(ValueError, match="no valid tokens"):
        evaluator.evaluate()


def test_evaluation_time_is_non_negative(components):
    evaluator = create_evaluator(components)

    metrics = evaluator.evaluate()

    assert metrics["evaluation_time_seconds"] >= 0


def test_metrics_are_stored(components):
    evaluator = create_evaluator(components)

    metrics = evaluator.evaluate()

    assert evaluator.evaluation_metrics == metrics
