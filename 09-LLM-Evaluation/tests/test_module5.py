
import math
import pytest
import torch

from types import SimpleNamespace
from src.perplexity_evaluator import PerplexityEvaluator


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 0
    pad_token = "<pad>"
    eos_token = "<eos>"


class FakeModel:
    def __init__(self):
        self.training = True

    def to(self, device):
        return self

    def eval(self):
        self.training = False

    def train(self):
        self.training = True

    def __call__(self, **kwargs):
        return SimpleNamespace(loss=torch.tensor(2.0))


@pytest.fixture
def dataset():
    return [
        {
            "input_ids": [1, 2, 3, 4],
            "attention_mask": [1, 1, 1, 1]
        },
        {
            "input_ids": [1, 2, 3],
            "attention_mask": [1, 1, 1]
        }
    ]


@pytest.fixture
def evaluator(dataset):
    return PerplexityEvaluator(
        model=FakeModel(),
        tokenizer=FakeTokenizer(),
        dataset=dataset,
        batch_size=2,
        device="cpu"
    )


def test_initialization(evaluator):
    assert evaluator.batch_size == 2
    assert str(evaluator.device) == "cpu"


def test_missing_model(dataset):
    with pytest.raises(ValueError):
        PerplexityEvaluator(None, FakeTokenizer(), dataset)


def test_missing_tokenizer(dataset):
    with pytest.raises(ValueError):
        PerplexityEvaluator(FakeModel(), None, dataset)


def test_empty_dataset():
    with pytest.raises(ValueError):
        PerplexityEvaluator(FakeModel(), FakeTokenizer(), [])


def test_invalid_batch_size(dataset):
    with pytest.raises(ValueError):
        PerplexityEvaluator(
            FakeModel(), FakeTokenizer(), dataset, batch_size=0
        )


def test_calculate_perplexity():
    assert PerplexityEvaluator.calculate_perplexity(2) == pytest.approx(
        math.exp(2)
    )


def test_zero_loss():
    assert PerplexityEvaluator.calculate_perplexity(0) == 1.0


def test_negative_loss():
    with pytest.raises(ValueError):
        PerplexityEvaluator.calculate_perplexity(-1)


def test_invalid_loss():
    with pytest.raises(ValueError):
        PerplexityEvaluator.calculate_perplexity("invalid")


def test_evaluate(evaluator):
    result = evaluator.evaluate()

    assert result["loss"] == pytest.approx(2.0)
    assert result["perplexity"] == pytest.approx(math.exp(2))
    assert result["total_samples"] == 2
    assert result["total_tokens"] > 0


def test_model_training_state_restored(evaluator):
    evaluator.evaluate()
    assert evaluator.model.training is True


def test_model_evaluation_mode_restored(evaluator):
    evaluator.model.eval()
    evaluator.evaluate()
    assert evaluator.model.training is False


def test_evaluation_time(evaluator):
    result = evaluator.evaluate()
    assert result["evaluation_time_seconds"] >= 0


def test_perplexity_is_positive(evaluator):
    result = evaluator.evaluate()
    assert result["perplexity"] > 0
