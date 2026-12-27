from functools import lru_cache

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    model_id: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    adapter_path: str = ""
    adapter_repo_id: str = ""
    hf_token: str = Field(
        default="",
        validation_alias=AliasChoices("HF_TOKEN", "HUGGINGFACE_API_KEY"),
    )
    tavily_api_key: str = ""
    system_prompt: str = (
        "You are Pico, a concise assistant. Answer the user's request directly. "
        "If you are unsure, say so."
    )
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    torch_dtype: str = "auto"
    host: str = "0.0.0.0"
    port: int = 8000


@lru_cache
def get_settings() -> Settings:
    return Settings()
