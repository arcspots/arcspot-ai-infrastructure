import pytest

from app.providers.base import InferenceProvider
from app.providers.mock import MockProvider
from app.providers.registry import (
    ProviderDefinition,
    ProviderRegistry,
    provider_registry,
)



@pytest.mark.parametrize(
    ("provider_name", "environment_variable"),
    [
        ("llama_cpp", "LLAMA_CPP_TIMEOUT_SECONDS"),
        ("ollama", "OLLAMA_TIMEOUT_SECONDS"),
    ],
)
@pytest.mark.parametrize(
    "timeout",
    ["nan", "inf", "-inf", "invalid"],
)
def test_registry_rejects_invalid_environment_timeout(
    monkeypatch,
    provider_name,
    environment_variable,
    timeout,
):
    monkeypatch.setenv(environment_variable, timeout)

    with pytest.raises(ValueError, match="timeout"):
        provider_registry.create(provider_name, {})

def test_global_registry_registers_expected_providers():
    assert provider_registry.names() == ("llama_cpp", "mock", "ollama")


def test_registry_supports_registered_provider():
    registry = ProviderRegistry()
    registry.register(
        ProviderDefinition(
            name="mock",
            factory=lambda options: MockProvider(),
            validate_options=lambda options, prefix: None,
        )
    )

    assert registry.supports("mock")
    assert not registry.supports("unknown")
    assert not registry.supports("MOCK")
    assert not registry.supports(None)



def test_registry_normalizes_registered_definition_name():
    registry = ProviderRegistry()
    registry.register(
        ProviderDefinition(
            name="  MOCK  ",
            factory=lambda options: MockProvider(),
            validate_options=lambda options, prefix: None,
        )
    )

    definition = registry.get("mock")

    assert definition.name == "mock"
    assert registry.names() == ("mock",)
    assert registry.supports("mock")


def test_registry_rejects_duplicate_names_after_normalization():
    registry = ProviderRegistry()

    registry.register(
        ProviderDefinition(
            name="mock",
            factory=lambda options: MockProvider(),
            validate_options=lambda options, prefix: None,
        )
    )

    with pytest.raises(ValueError, match="registrado"):
        registry.register(
            ProviderDefinition(
                name=" MOCK ",
                factory=lambda options: MockProvider(),
                validate_options=lambda options, prefix: None,
            )
        )

def test_registry_rejects_duplicate_provider():
    registry = ProviderRegistry()
    definition = ProviderDefinition(
        name="mock",
        factory=lambda options: MockProvider(),
        validate_options=lambda options, prefix: None,
    )

    registry.register(definition)

    with pytest.raises(ValueError, match="registrado"):
        registry.register(definition)


def test_registry_rejects_empty_provider_name():
    registry = ProviderRegistry()

    with pytest.raises(ValueError, match="ser vazio"):
        registry.register(
            ProviderDefinition(
                name=" ",
                factory=lambda options: MockProvider(),
                validate_options=lambda options, prefix: None,
            )
        )


def test_registry_rejects_unknown_provider():
    registry = ProviderRegistry()

    with pytest.raises(RuntimeError, match="Unsupported ARCSPOT_PROVIDER"):
        registry.get("unknown")


def test_registry_creates_independent_provider_instances():
    first = provider_registry.create("mock")
    second = provider_registry.create("mock")

    assert isinstance(first, InferenceProvider)
    assert isinstance(second, InferenceProvider)
    assert first is not second


def test_registry_delegates_option_validation():
    registry = ProviderRegistry()
    received = {}

    def validator(options, prefix):
        received["options"] = options
        received["prefix"] = prefix

    registry.register(
        ProviderDefinition(
            name="mock",
            factory=lambda options: MockProvider(),
            validate_options=validator,
        )
    )

    options = {"custom": "value"}
    registry.validate_options("mock", options, "worker.provider_options")

    assert received["options"] is options
    assert received["prefix"] == "worker.provider_options"


def test_registry_uses_environment_provider_when_name_is_omitted(monkeypatch):
    monkeypatch.setenv("ARCSPOT_PROVIDER", "mock")

    provider = provider_registry.create()

    assert isinstance(provider, MockProvider)


def test_registry_create_rejects_unknown_llama_options():
    with pytest.raises(ValueError, match="invalidas para llama_cpp"):
        provider_registry.create(
            "llama_cpp",
            {"unknown_option": True},
        )




def test_registry_creates_ollama_provider():
    from app.providers.ollama import OllamaProvider

    provider = provider_registry.create(
        "ollama",
        {
            "base_url": "http://localhost:11434",
            "model": "qwen2.5:0.5b",
            "timeout": 30,
        },
    )

    assert isinstance(provider, OllamaProvider)


def test_registry_validates_ollama_options():
    with pytest.raises(ValueError, match="invalidas para ollama"):
        provider_registry.create(
            "ollama",
            {"unknown_option": True},
        )


@pytest.mark.parametrize(
    "timeout",
    [
        0,
        -1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_registry_rejects_invalid_ollama_timeout(timeout):
    with pytest.raises(ValueError, match="timeout"):
        provider_registry.create(
            "ollama",
            {"timeout": timeout},
        )


def test_registry_validates_ollama_options_through_config_validator():
    with pytest.raises(ValueError, match="invalidas para ollama"):
        provider_registry.validate_options(
            "ollama",
            {"unknown_option": True},
            "worker.provider_options",
        )

def test_registry_rejects_invalid_definition_type():
    registry = ProviderRegistry()

    with pytest.raises(TypeError, match="ProviderDefinition"):
        registry.register(None)


@pytest.mark.parametrize(
    "definition",
    [
        ProviderDefinition(
            name="custom",
            factory=None,
            validate_options=lambda options, prefix: None,
        ),
        ProviderDefinition(
            name="custom",
            factory=lambda options: MockProvider(),
            validate_options=None,
        ),
    ],
)
def test_registry_rejects_non_callable_definition_handlers(definition):
    registry = ProviderRegistry()

    with pytest.raises(TypeError, match="callable"):
        registry.register(definition)


def test_registry_create_validates_options_before_factory():
    registry = ProviderRegistry()
    factory_state = {"called": False}
    validator_state = {}

    def validator(options, prefix):
        validator_state["options"] = options
        validator_state["prefix"] = prefix
        raise ValueError("Options rejected by the validator.")

    def factory(options):
        factory_state["called"] = True
        return MockProvider()

    registry.register(
        ProviderDefinition(
            name="custom",
            factory=factory,
            validate_options=validator,
        )
    )

    options = {"invalid": True}

    with pytest.raises(
        ValueError,
        match="Options rejected by the validator",
    ):
        registry.create("custom", options)

    assert validator_state == {
        "options": options,
        "prefix": "provider_options",
    }
    assert factory_state["called"] is False


def test_registry_rejects_factory_result_that_is_not_inference_provider():
    registry = ProviderRegistry()
    registry.register(
        ProviderDefinition(
            name="invalid",
            factory=lambda options: object(),
            validate_options=lambda options, prefix: None,
        )
    )

    with pytest.raises(TypeError, match="InferenceProvider"):
        registry.create("invalid")


def test_registry_rejects_non_string_definition_name():
    registry = ProviderRegistry()
    definition = ProviderDefinition(
        name=123,
        factory=lambda options: MockProvider(),
        validate_options=lambda options, prefix: None,
    )

    with pytest.raises(TypeError, match="name"):
        registry.register(definition)


def test_registry_create_rejects_non_dict_provider_options():
    with pytest.raises(ValueError, match="provider_options"):
        provider_registry.create("llama_cpp", [])


def test_registry_rejects_oversized_timeout():
    with pytest.raises(ValueError, match="timeout"):
        provider_registry.validate_options(
            "llama_cpp",
            {"timeout": 10**10000},
            "provider_options",
        )


@pytest.mark.parametrize("field", ["base_url", "model"])
def test_registry_rejects_empty_ollama_configuration_fields(field):
    with pytest.raises(ValueError, match=field):
        provider_registry.create(
            "ollama",
            {field: "   "},
        )


def test_mock_factory_rejects_non_empty_options_directly():
    from app.providers.registry import _create_mock

    with pytest.raises(RuntimeError, match="MockProvider"):
        _create_mock({"unexpected": True})


def test_registry_rejects_mock_options_with_runtime_error():
    with pytest.raises(RuntimeError, match="MockProvider"):
        provider_registry.create("mock", {"unexpected": True})


def test_registry_rejects_boolean_timeout():
    with pytest.raises(ValueError, match="timeout"):
        provider_registry.validate_options(
            "llama_cpp",
            {"timeout": True},
            "provider_options",
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("base_url", None),
        ("base_url", "   "),
        ("model", None),
        ("model", "   "),
    ],
)
def test_registry_rejects_invalid_llama_configuration_fields(field, value):
    with pytest.raises(ValueError, match=field):
        provider_registry.create(
            "llama_cpp",
            {field: value},
        )


def test_registry_rejects_non_boolean_stream_include_usage():
    with pytest.raises(ValueError, match="stream_include_usage"):
        provider_registry.create(
            "llama_cpp",
            {"stream_include_usage": "true"},
        )

