import threading
from collections.abc import Iterator
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

from app.config import Settings
from app.schemas import Message


def resolve_runtime(dtype_name: str) -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        device = "cuda"
        default = torch.float16
    elif torch.backends.mps.is_available():
        device = "mps"
        default = torch.float16
    else:
        device = "cpu"
        default = torch.float32

    mapping = {
        "auto": default,
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }
    try:
        return device, mapping[dtype_name]
    except KeyError as exc:
        raise ValueError(
            "TORCH_DTYPE must be auto, float16, float32, or bfloat16"
        ) from exc


class PicoModel:
    """Pico's instruction layer (and optional LoRA) on a Llama-architecture base."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.device, self.dtype = resolve_runtime(settings.torch_dtype)
        self.tokenizer = AutoTokenizer.from_pretrained(settings.model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            settings.model_id,
            dtype=self.dtype,
            low_cpu_mem_usage=True,
        )
        if settings.adapter_path or settings.adapter_repo_id:
            self.model = load_adapter(self.model, settings)

        self.model.to(self.device)
        self.model.eval()
        if self.model.generation_config is not None:
            self.model.generation_config.max_length = None
        self._lock = threading.Lock()

    def info(self) -> dict[str, str | None]:
        return {
            "model_id": self.settings.model_id,
            "adapter_path": self.settings.adapter_repo_id or self.settings.adapter_path or None,
            "device": self.device,
            "dtype": str(self.dtype).replace("torch.", ""),
        }

    @property
    def context_window(self) -> int:
        configured_limit = getattr(self.model.config, "max_position_embeddings", None)
        if isinstance(configured_limit, int) and 0 < configured_limit < 1_000_000:
            return configured_limit
        tokenizer_limit = self.tokenizer.model_max_length
        if 0 < tokenizer_limit < 1_000_000:
            return tokenizer_limit
        return 2048

    def input_token_count(
        self,
        messages: list[Message],
        *,
        system: str | None,
    ) -> int:
        rendered = self._render(self._build_messages(messages, system))
        return len(self.tokenizer(rendered)["input_ids"])

    def generate(
        self,
        messages: list[Message],
        *,
        system: str | None,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> str:
        parts = list(
            self._complete(
                messages,
                system=system,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        )
        return "".join(parts).strip()

    def stream(
        self,
        messages: list[Message],
        *,
        system: str | None,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> Iterator[str]:
        yield from self._complete(
            messages,
            system=system,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    def _complete(
        self,
        messages: list[Message],
        *,
        system: str | None,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> Iterator[str]:
        inputs = self._encode(messages, system)
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
            timeout=300,
        )
        kwargs = {
            **inputs,
            **self._generation_kwargs(max_new_tokens, temperature, top_p),
            "streamer": streamer,
        }
        error: list[BaseException] = []

        def run() -> None:
            try:
                with torch.inference_mode():
                    self.model.generate(**kwargs)
            except BaseException as exc:
                error.append(exc)
            finally:
                streamer.end()

        with self._lock:
            worker = threading.Thread(target=run, daemon=True)
            worker.start()
            try:
                for text in streamer:
                    if text:
                        yield text
            finally:
                worker.join()

        if error:
            raise error[0]

    def _encode(self, messages: list[Message], system: str | None) -> dict[str, torch.Tensor]:
        rendered = self._render(self._build_messages(messages, system))
        encoded = self.tokenizer(rendered, return_tensors="pt")
        return {key: value.to(self.device) for key, value in encoded.items()}

    def _build_messages(self, messages: list[Message], system: str | None) -> list[dict[str, str]]:
        built = [{"role": message.role, "content": message.content} for message in messages]
        if built[0]["role"] == "system":
            return built
        prompt = system if system is not None else self.settings.system_prompt
        return [{"role": "system", "content": prompt}, *built]

    def _render(self, messages: list[dict[str, str]]) -> str:
        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        lines = [f"{message['role'].capitalize()}: {message['content']}" for message in messages]
        lines.append("Assistant:")
        return "\n".join(lines)

    def _generation_kwargs(
        self,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
    ) -> dict[str, object]:
        kwargs: dict[str, object] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "do_sample": temperature > 0,
        }
        if temperature > 0:
            kwargs["temperature"] = temperature
            kwargs["top_p"] = top_p
        return kwargs


def load_adapter(model: torch.nn.Module, settings: Settings) -> torch.nn.Module:
    if settings.adapter_path and settings.adapter_repo_id:
        raise ValueError("Set only one of ADAPTER_PATH or ADAPTER_REPO_ID")

    from peft import PeftModel

    if settings.adapter_repo_id:
        return PeftModel.from_pretrained(
            model,
            settings.adapter_repo_id,
            token=settings.hf_token or None,
        )

    adapter_path = Path(settings.adapter_path).expanduser()
    if not adapter_path.is_absolute():
        adapter_path = adapter_path.resolve()
    if not (
        (adapter_path / "adapter_config.json").is_file()
        and (
            (adapter_path / "adapter_model.safetensors").is_file()
            or (adapter_path / "adapter_model.bin").is_file()
        )
    ):
        raise FileNotFoundError(
            f"LoRA adapter not found or incomplete at '{adapter_path}'. "
            "Set ADAPTER_PATH to the local directory containing "
            "adapter_config.json and adapter_model.safetensors (or adapter_model.bin)."
        )
    return PeftModel.from_pretrained(model, str(adapter_path))
