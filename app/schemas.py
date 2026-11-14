from typing import Literal
from uuid import uuid4
import time

from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str = "arcspot-mock"
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    max_tokens: int = Field(default=24, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    request_id: str = Field(default_factory=lambda: uuid4().hex)


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[dict]
    usage: dict
