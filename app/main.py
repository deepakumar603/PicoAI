import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from app.config import Settings, get_settings
from app.llm import PicoModel
from app.schemas import ChatRequest, ChatResponse, Message, ModelInfo
from app.web_search import (
    NpmRegistry,
    TavilySearch,
    WebSearchError,
    format_research_context,
    format_source_citations,
    is_freshness_sensitive,
    npm_package_for_query,
    WebSource,
)

logger = logging.getLogger("pico")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info("Loading %s", settings.model_id)
    app.state.model = PicoModel(settings)
    app.state.web_search = TavilySearch(settings.tavily_api_key)
    app.state.npm_registry = NpmRegistry()
    logger.info("Ready on %s", app.state.model.device)
    yield


app = FastAPI(title="Pico", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict[str, str]:
    model: PicoModel = app.state.model
    return {"status": "ok", "device": model.device}


@app.get("/v1/model", response_model=ModelInfo)
def model_info() -> ModelInfo:
    model: PicoModel = app.state.model
    return ModelInfo(**model.info())


@app.post("/v1/chat", response_model=None)
async def chat(body: ChatRequest) -> ChatResponse | StreamingResponse:
    settings = get_settings()
    model: PicoModel = app.state.model
    max_new_tokens = body.max_new_tokens or settings.max_new_tokens
    messages, research_system, lookup_error, sources, direct_answer = await _prepare_request(
        model,
        body.messages,
        body.system,
        settings,
        max_new_tokens,
    )
    if lookup_error is not None:
        if sources:
            lookup_error += format_source_citations(sources)
        if body.stream:
            return StreamingResponse(
                _static_events(lookup_error),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return ChatResponse(model=settings.model_id, content=lookup_error)

    if direct_answer is not None:
        content = direct_answer + format_source_citations(sources)
        if body.stream:
            return StreamingResponse(
                _static_events(content),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            )
        return ChatResponse(model=settings.model_id, content=content)

    params = _params(body, settings)
    params["system"] = research_system
    if body.stream:
        return StreamingResponse(
            _events(model, messages, params, sources),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )
    try:
        content = await asyncio.to_thread(model.generate, messages, **params)
    except Exception as exc:
        logger.exception("Generation failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    if sources:
        content += format_source_citations(sources)
    return ChatResponse(model=settings.model_id, content=content)


async def _prepare_request(
    model: PicoModel,
    messages: list[Message],
    system: str | None,
    settings: Settings,
    max_new_tokens: int,
) -> tuple[list[Message], str | None, str | None, list[WebSource], str | None]:
    if not is_freshness_sensitive(messages):
        return messages, system, None, [], None

    query = next(message.content for message in reversed(messages) if message.role == "user")
    npm_package = npm_package_for_query(query)
    if npm_package is not None:
        try:
            release = await app.state.npm_registry.lookup(npm_package)
        except WebSearchError as exc:
            logger.warning("npm release lookup failed: %s", exc)
        else:
            return messages, system, None, [release.source], release.answer

    try:
        sources = await app.state.web_search.search(query)
    except WebSearchError as exc:
        logger.warning("Freshness lookup failed: %s", exc)
        if not settings.tavily_api_key.strip():
            return (
                messages,
                system,
                "I can't verify this with live sources because web search is not configured. "
                "Set TAVILY_API_KEY and try again.",
                [],
                None,
            )
        return (
            messages,
            system,
            "I couldn't verify this with live sources because the web lookup failed. "
            "I won't guess; please try again later.",
            [],
            None,
        )

    if not sources:
        return (
            messages,
            system,
            "I couldn't find current sources to verify this, so I can't give a reliable answer.",
            [],
            None,
        )

    base_input_tokens = await asyncio.to_thread(
        model.input_token_count,
        messages,
        system=system,
    )
    token_budget = min(
        768,
        model.context_window - base_input_tokens - max_new_tokens - 32,
    )
    while token_budget > 0:
        formatted_research = format_research_context(
            query,
            sources,
            model.tokenizer,
            max_tokens=token_budget,
        )
        if formatted_research is None:
            break
        research, included_sources = formatted_research

        if messages[0].role == "system":
            candidate_messages = [
                messages[0].model_copy(
                    update={"content": f"{messages[0].content}\n\n{research}"}
                ),
                *messages[1:],
            ]
            candidate_system = system
        else:
            base_system = system if system is not None else settings.system_prompt
            candidate_messages = messages
            candidate_system = f"{base_system}\n\n{research}"

        input_tokens = await asyncio.to_thread(
            model.input_token_count,
            candidate_messages,
            system=candidate_system,
        )
        if input_tokens + max_new_tokens <= model.context_window:
            if len(included_sources) < 2:
                return (
                    messages,
                    system,
                    "I found fewer than two independent sources, so I can't verify this "
                    "current information reliably.",
                    included_sources,
                    None,
                )
            return candidate_messages, candidate_system, None, included_sources, None

        overflow = input_tokens + max_new_tokens - model.context_window
        token_budget -= max(32, overflow + 16)

    return (
        messages,
        system,
        "I found live sources, but couldn't fit verifiable evidence in this conversation's "
        "context window. Start a new conversation or shorten the history and try again.",
        [],
        None,
    )


def _params(body: ChatRequest, settings: Settings) -> dict[str, object]:
    return {
        "system": body.system,
        "max_new_tokens": body.max_new_tokens or settings.max_new_tokens,
        "temperature": settings.temperature if body.temperature is None else body.temperature,
        "top_p": settings.top_p if body.top_p is None else body.top_p,
    }


async def _events(
    model: PicoModel,
    messages: list[Message],
    params: dict[str, object],
    sources: list[WebSource],
) -> AsyncIterator[str]:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[str | BaseException | None] = asyncio.Queue()

    def produce() -> None:
        try:
            for chunk in model.stream(messages, **params):
                loop.call_soon_threadsafe(queue.put_nowait, chunk)
        except BaseException as exc:
            loop.call_soon_threadsafe(queue.put_nowait, exc)
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    threading.Thread(target=produce, daemon=True).start()
    while True:
        item = await queue.get()
        if item is None:
            break
        if isinstance(item, BaseException):
            payload = json.dumps({"error": str(item)})
            yield f"data: {payload}\n\n"
            return
        yield f"data: {json.dumps({'content': item})}\n\n"

    if sources:
        yield f"data: {json.dumps({'content': format_source_citations(sources)})}\n\n"
    yield "data: [DONE]\n\n"

async def _static_events(content: str) -> AsyncIterator[str]:
    yield f"data: {json.dumps({'content': content})}\n\n"
    yield "data: [DONE]\n\n"
