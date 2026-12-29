"""Application settings. Only credentials and paths are configurable."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # "gemini" or "grok". The API key comes from Google AI Studio or xAI.
    llm_provider: Literal["gemini", "grok"] = "gemini"
    llm_api_key: str = ""
    # Optional. Leave empty to use the provider's default model.
    llm_model: str = Field(default="", max_length=200)
    # Local Qdrant data folder, used when qdrant_url is empty.
    qdrant_path: str = "./data/qdrant"
    # Optional Qdrant server, for example http://localhost:6333.
    qdrant_url: str = ""
    # Upload cap in megabytes. Bounded so a typo cannot disable the limit
    # (0/negative rejected every upload; huge values risk filling memory,
    # since uploads are buffered before indexing).
    max_upload_mb: int = Field(default=10, ge=1, le=100)

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_provider(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("llm_api_key", "llm_model", "qdrant_path", "qdrant_url")
    @classmethod
    def _strip(cls, value: str) -> str:
        return value.strip()

    @field_validator("llm_model")
    @classmethod
    def _model_has_no_spaces(cls, value: str) -> str:
        if any(char.isspace() for char in value):
            raise ValueError("LLM_MODEL must be a single model name, without spaces")
        return value

    @field_validator("qdrant_path")
    @classmethod
    def _path_not_empty(cls, value: str) -> str:
        if not value:
            raise ValueError("QDRANT_PATH must not be empty")
        return value

    @field_validator("qdrant_url")
    @classmethod
    def _url_is_http(cls, value: str) -> str:
        if value and not value.startswith(("http://", "https://")):
            raise ValueError("QDRANT_URL must start with http:// or https://")
        return value.rstrip("/")


@lru_cache
def get_settings() -> Settings:
    return Settings()
