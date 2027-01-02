"""Application settings. Only credentials and paths are configurable."""

from functools import lru_cache
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _normalize_origin(origin: str) -> str:
    """Return one CORS origin in canonical scheme://host[:port] form.

    Browsers send origins in exactly that form, so anything else (a bare
    host like "retrieva.vercel.app", or a URL with a path) would silently
    never match and the deployed frontend would just fail to call the API.
    Reject it at startup instead. "*" is allowed as an explicit wildcard.
    """
    if origin == "*":
        return origin
    parsed = urlparse(origin)
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
        or any(char.isspace() for char in origin)
    ):
        raise ValueError(
            "CORS_ORIGINS entries must be origins like "
            f"https://retrieva.vercel.app (got {origin!r})"
        )
    host = parsed.hostname
    if ":" in host:  # IPv6 literal needs its brackets back
        host = f"[{host}]"
    try:
        parsed_port = parsed.port
    except ValueError:
        raise ValueError(
            f"CORS_ORIGINS entry has an invalid port: {origin!r}"
        ) from None
    # Browsers omit a scheme's default port from the Origin header, so
    # keeping ":443" on an https origin (or ":80" on http) would silently
    # never match, exactly like the malformed origins rejected above.
    if parsed_port == {"http": 80, "https": 443}[parsed.scheme]:
        parsed_port = None
    port = f":{parsed_port}" if parsed_port else ""
    return f"{parsed.scheme}://{host}{port}"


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
    # Comma-separated browser origins allowed to call the API, e.g.
    # "https://retrieva.vercel.app". Empty = same-origin only (default,
    # used when the backend also serves the built frontend).
    cors_origins: str = ""

    @property
    def cors_origin_list(self) -> list[str]:
        # Already normalized and de-duplicated by the validator below.
        return [origin for origin in self.cors_origins.split(",") if origin]

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _normalize_provider(cls, value: object) -> object:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("llm_api_key", "llm_model", "qdrant_path", "qdrant_url",
                     "cors_origins")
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
        if not value:
            return value
        parsed = urlparse(value)
        # "http://" alone, or a URL with spaces, passed the old prefix check
        # and only failed later inside the Qdrant client with a vague error.
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or any(char.isspace() for char in value)
        ):
            raise ValueError(
                "QDRANT_URL must be a full URL like http://localhost:6333"
            )
        return value.rstrip("/")

    @field_validator("cors_origins")
    @classmethod
    def _origins_are_valid(cls, value: str) -> str:
        origins: list[str] = []
        for entry in value.split(","):
            entry = entry.strip()
            if not entry:
                continue
            normalized = _normalize_origin(entry)
            if normalized not in origins:
                origins.append(normalized)
        return ",".join(origins)


@lru_cache
def get_settings() -> Settings:
    return Settings()
