
import pytest
import torch

from types import SimpleNamespace
from src.base_model_loader import BaseModelLoader


class FakeTokenizer:
    def __init__(self):
        self.pad_token = None
        self.eos_token = "<EOS>"
        self.pad_token_id = 0
        self.vocab = {"hello": 1, "world": 2}

    def __len__(self):
        return 10

    def __call__(self, prompt, return_tensors=None):
        return {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.tensor([[1, 1]])
        }

    def decode(self, token_ids, skip_special_tokens=True):
        return " generated response"


class FakeModel:
    def __init__(self):
        self.config = SimpleNamespace(
            model_type="fake-model",
            pad_token_id=None
        )
        self.parameter = torch.nn.Parameter(torch.ones(2))
        self.eval_called = False
        self.device = None

    def to(self, device):
        self.device = device
        return self

    def eval(self):
        self.eval_called = True
        return self

    def parameters(self):
        return [self.parameter]

    def generate(self, input_ids, attention_mask, **kwargs):
        return torch.tensor([[1, 2, 3, 4]])


@pytest.fixture
def loader():
    return BaseModelLoader(
        model_name="fake-model",
        device="cpu",
        model=FakeModel(),
        tokenizer=FakeTokenizer()
    )


def test_initialization(loader):
    assert loader.model_name == "fake-model"
    assert loader.device == "cpu"


def test_tokenizer_padding_configuration(loader):
    assert loader.tokenizer.pad_token == "<EOS>"


def test_model_moved_to_device(loader):
    assert loader.model.device == "cpu"


def test_model_set_to_evaluation_mode(loader):
    assert loader.model.eval_called is True


def test_model_padding_token_configuration(loader):
    assert loader.model.config.pad_token_id == 0


def test_invalid_model_name():
    with pytest.raises(ValueError):
        BaseModelLoader(model_name="")


def test_invalid_device():
    with pytest.raises(ValueError):
        BaseModelLoader(device="tpu")


def test_cuda_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA"):
        BaseModelLoader(device="cuda")


def test_auto_device_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    result = BaseModelLoader(device="auto")

    assert result.device == "cpu"


def test_load_tokenizer(loader):
    assert loader.load_tokenizer() is loader.tokenizer


def test_load_model(loader):
    assert loader.load_model() is loader.model


def test_load_returns_components(loader):
    result = loader.load()

    assert result["model"] is loader.model
    assert result["tokenizer"] is loader.tokenizer
    assert result["device"] == "cpu"
    assert result["model_name"] == "fake-model"


def test_get_model_info(loader):
    info = loader.get_model_info()

    assert info["model_name"] == "fake-model"
    assert info["device"] == "cpu"
    assert info["model_type"] == "fake-model"
    assert info["vocabulary_size"] == 10
    assert info["parameter_count"] == 2


def test_get_model_info_before_loading():
    loader = BaseModelLoader(device="cpu")

    with pytest.raises(RuntimeError):
        loader.get_model_info()


def test_generate_response(loader):
    result = loader.generate("hello world")

    assert result == " generated response"


def test_generate_with_custom_parameters(loader):
    result = loader.generate(
        "hello",
        max_new_tokens=20,
        temperature=0.5,
        do_sample=False
    )

    assert isinstance(result, str)


def test_generate_empty_prompt(loader):
    with pytest.raises(ValueError):
        loader.generate("  ")


def test_generate_non_string_prompt(loader):
    with pytest.raises(ValueError):
        loader.generate(123)


def test_generate_invalid_max_new_tokens(loader):
    with pytest.raises(ValueError):
        loader.generate("hello", max_new_tokens=0)


def test_generate_invalid_temperature(loader):
    with pytest.raises(ValueError):
        loader.generate("hello", temperature=0)


def test_generate_invalid_sampling_value(loader):
    with pytest.raises(ValueError):
        loader.generate("hello", do_sample="yes")


def test_unload(loader):
    loader.unload()

    assert loader.model is None
    assert loader.tokenizer is None


def test_generate_loads_components_lazily():
    loader = BaseModelLoader(device="cpu")
    loader.model = FakeModel()
    loader.tokenizer = FakeTokenizer()

    result = loader.generate("hello")

    assert result == " generated response"
