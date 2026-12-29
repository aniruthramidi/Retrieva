import pytest
from pydantic import ValidationError

from app.config import Settings


def make(**kwargs) -> Settings:
    return Settings(_env_file=None, **kwargs)


def test_defaults_are_sane(monkeypatch):
    for name in ("LLM_PROVIDER", "LLM_API_KEY", "LLM_MODEL", "QDRANT_PATH",
                 "QDRANT_URL", "MAX_UPLOAD_MB"):
        monkeypatch.delenv(name, raising=False)
    settings = make()
    assert settings.llm_provider == "gemini"
    assert settings.max_upload_mb == 10
    assert settings.qdrant_url == ""


def test_provider_is_case_and_space_insensitive():
    assert make(llm_provider=" Gemini ").llm_provider == "gemini"
    assert make(llm_provider="GROK").llm_provider == "grok"
    with pytest.raises(ValidationError):
        make(llm_provider="openai")


def test_strings_are_stripped():
    settings = make(llm_api_key="  key  ", qdrant_url=" http://localhost:6333/ ")
    assert settings.llm_api_key == "key"
    assert settings.qdrant_url == "http://localhost:6333"


@pytest.mark.parametrize("value", [0, -1, 101, 10_000])
def test_max_upload_mb_is_bounded(value):
    with pytest.raises(ValidationError):
        make(max_upload_mb=value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"qdrant_url": "localhost:6333"},
        {"qdrant_url": "ftp://example.com"},
        {"qdrant_path": "   "},
        {"llm_model": "two words"},
    ],
)
def test_invalid_values_fail_fast_with_a_clear_error(kwargs):
    with pytest.raises(ValidationError):
        make(**kwargs)


def test_cors_origins_parsed():
    assert make(cors_origins="").cors_origin_list == []
    s = make(cors_origins=" https://a.vercel.app/, https://b.example.com ")
    assert s.cors_origin_list == ["https://a.vercel.app", "https://b.example.com"]
