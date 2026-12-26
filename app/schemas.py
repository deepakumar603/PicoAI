from typing import Literal

from pydantic import BaseModel, Field


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1)
    system: str | None = None
    max_new_tokens: int | None = Field(default=None, ge=1, le=2048)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    stream: bool = False


class ChatResponse(BaseModel):
    model: str
    content: str


class ModelInfo(BaseModel):
    model_id: str
    adapter_path: str | None
    device: str
    dtype: str
