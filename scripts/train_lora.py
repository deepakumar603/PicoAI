#!/usr/bin/env python3
"""Fine-tune a LoRA adapter from chat data and PDF reference documents."""

import argparse
import json
import re
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from pypdf import PdfReader
from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)


class HubSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    adapter_repo_id: str = ""
    hf_token: str = Field(
        default="",
        validation_alias=AliasChoices("HF_TOKEN", "HUGGINGFACE_API_KEY"),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Pico LoRA adapter")
    parser.add_argument("--model-id", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument(
        "--dataset",
        action="append",
        dest="datasets",
        help="JSON or JSONL filename/path to train on; repeat to select multiple (default: all in --data-dir)",
    )
    parser.add_argument("--data-dir", default="data", help="Folder to scan for JSON and JSONL files")
    parser.add_argument("--pdf-dir", help="Optional folder to scan recursively for PDFs")
    parser.add_argument("--output-dir", default="adapters/pico-lora")
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Upload the trained adapter and tokenizer to the Hugging Face Hub",
    )
    parser.add_argument("--system-prompt", default="")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--pdf-chunk-tokens", type=int, default=700)
    parser.add_argument("--qa-per-chunk", type=int, default=3)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.05)
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "float32", "bfloat16"),
        default="auto",
    )
    return parser.parse_args()


def resolve_dtype(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float32":
        return torch.float32
    if torch.cuda.is_available() or torch.backends.mps.is_available():
        return torch.float16
    return torch.float32


def resolve_hub_repo_id(push_to_hub: bool, configured_repo_id: str) -> str | None:
    if not push_to_hub:
        return None
    repo_id = configured_repo_id.strip()
    if not repo_id:
        raise ValueError("Set ADAPTER_REPO_ID in .env before using --push-to-hub")
    return repo_id


def resolve_messages(example: dict[str, object], system_prompt: str) -> list[dict[str, str]]:
    if "messages" in example:
        messages = example["messages"]
        if not isinstance(messages, list):
            raise ValueError("Each example's 'messages' value must be a list")
        return [
            {"role": str(message["role"]), "content": str(message["content"])}
            for message in messages
        ]

    if "instruction" not in example or "output" not in example:
        raise ValueError(
            "Dataset rows must contain either 'messages' or 'instruction' and 'output'"
        )

    instruction = str(example["instruction"])
    input_text = str(example.get("input", "")).strip()
    if input_text:
        instruction = f"{instruction}\n\n{input_text}"

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.extend(
        [
            {"role": "user", "content": instruction},
            {"role": "assistant", "content": str(example["output"])},
        ]
    )
    return messages


def extract_pdf_text(pdf_path: Path) -> str:
    pages = [page.extract_text() or "" for page in PdfReader(str(pdf_path)).pages]
    text = "\n\n".join(page.strip() for page in pages if page.strip())
    if not text:
        raise ValueError(
            f"No selectable text found in {pdf_path}. Scanned PDFs need OCR before training."
        )
    return text


def select_dataset_paths(data_dir: Path, requested: list[str] | None) -> list[Path]:
    supported_extensions = {".json", ".jsonl"}
    discovered = (
        sorted(
            path
            for path in data_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in supported_extensions
        )
        if data_dir.is_dir()
        else []
    )
    if requested is None:
        return discovered

    selected: list[Path] = []
    for name in requested:
        candidate = Path(name).expanduser()
        if candidate.is_file():
            if candidate.suffix.lower() not in supported_extensions:
                raise ValueError(f"Dataset must be a .json or .jsonl file: {candidate}")
            matches = [candidate.resolve()]
        else:
            query = name.replace("\\", "/").strip("/")
            matches = [
                path
                for path in discovered
                if query
                in {
                    path.name,
                    path.stem,
                    path.relative_to(data_dir).as_posix(),
                    path.relative_to(data_dir).with_suffix("").as_posix(),
                }
            ]

        if not matches:
            raise FileNotFoundError(
                f"Could not find JSON or JSONL dataset '{name}' in {data_dir}"
            )
        if len(matches) > 1:
            raise ValueError(
                f"Dataset name '{name}' is ambiguous; specify its relative path under {data_dir}"
            )
        if matches[0] not in selected:
            selected.append(matches[0])

    return selected


def chunk_text(
    text: str,
    tokenizer: PreTrainedTokenizerBase,
    max_tokens: int,
) -> list[str]:
    token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    return [
        tokenizer.decode(token_ids[start : start + max_tokens], skip_special_tokens=True).strip()
        for start in range(0, len(token_ids), max_tokens)
        if token_ids[start : start + max_tokens]
    ]


def parse_qa_pairs(generated_text: str) -> list[tuple[str, str]]:
    label_pattern = re.compile(
        r"^\s*\*{0,2}(Q(?:uestion)?|A(?:nswer)?)(?:\s*\d+)?\s*[:.)-]\s*(.*?)\s*\*{0,2}\s*$",
        re.IGNORECASE,
    )
    pairs: list[tuple[str, str]] = []
    question: str | None = None
    answer_lines: list[str] = []

    def save_pair() -> None:
        if question and answer_lines:
            pairs.append((question, " ".join(answer_lines).strip()))

    for line in generated_text.splitlines():
        match = label_pattern.match(line)
        if not match:
            if answer_lines and line.strip():
                answer_lines.append(line.strip())
            continue

        label, value = match.groups()
        if label.lower().startswith("q"):
            save_pair()
            question = value.strip()
            answer_lines = []
        elif question:
            answer_lines = [value.strip()]

    save_pair()
    return [(question, answer) for question, answer in pairs if question and answer]


def render_prompt(
    tokenizer: PreTrainedTokenizerBase,
    messages: list[dict[str, str]],
) -> str:
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    return "\n".join(
        f"{message['role'].capitalize()}: {message['content']}" for message in messages
    ) + "\nAssistant:"


def generate_qa_pairs(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    text: str,
    *,
    count: int,
    device: str,
    source: Path,
    chunk_number: int,
) -> list[dict[str, object]]:
    messages = [
        {
            "role": "system",
            "content": (
                "Create concise question and answer pairs using only the reference text. "
                "Do not add outside facts. Output each pair exactly as two lines: "
                "Q: question then A: answer. Do not number the pairs."
            ),
        },
        {
            "role": "user",
            "content": f"Create {count} useful pairs from this reference:\n\n{text}",
        },
    ]
    encoded = tokenizer(render_prompt(tokenizer, messages), return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=min(512, count * 160),
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    prompt_length = encoded["input_ids"].shape[1]
    generated_text = tokenizer.decode(
        generated[0][prompt_length:],
        skip_special_tokens=True,
    )
    pairs = parse_qa_pairs(generated_text)
    if not pairs:
        raise ValueError(
            f"Could not parse generated Q&A for {source}, chunk {chunk_number}. "
            "Try a different base model or reduce --qa-per-chunk."
        )

    return [
        {
            "kind": "chat",
            "text": "",
            "messages_json": json.dumps(
                [
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": answer},
                ]
            ),
        }
        for question, answer in pairs[:count]
    ]


def main() -> None:
    args = parse_args()
    settings = HubSettings()
    hub_repo_id = resolve_hub_repo_id(args.push_to_hub, settings.adapter_repo_id)
    if args.max_length < 2 or args.pdf_chunk_tokens < 1 or args.qa_per_chunk < 1:
        raise ValueError("--max-length must be at least 2; PDF chunk and Q&A counts must be positive")
    if not 0 <= args.test_size < 1:
        raise ValueError("--test-size must be between 0 and 1")
    torch.manual_seed(args.seed)

    examples: list[dict[str, object]] = []
    dataset_paths = select_dataset_paths(Path(args.data_dir).expanduser(), args.datasets)
    for dataset_path in dataset_paths:
        raw = load_dataset("json", data_files=str(dataset_path), split="train")
        if not raw:
            raise ValueError(f"Dataset is empty: {dataset_path}")
        examples.extend(
            {
                "kind": "chat",
                "text": "",
                "messages_json": json.dumps(resolve_messages(row, args.system_prompt)),
            }
            for row in raw
        )

    if args.pdf_dir:
        pdf_dir = Path(args.pdf_dir).expanduser()
        if not pdf_dir.is_dir():
            raise FileNotFoundError(f"PDF directory not found: {pdf_dir}")
        pdf_paths = sorted(
            path
            for path in pdf_dir.rglob("*")
            if path.is_file() and path.suffix.lower() == ".pdf"
        )
    else:
        pdf_paths = []
    if not examples and not pdf_paths:
        raise FileNotFoundError(
            "No training data found. Add JSON/JSONL files under --data-dir "
            "or pass --pdf-dir with a folder containing PDFs."
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    pdf_chunks: list[tuple[Path, int, str]] = []
    for pdf_path in pdf_paths:
        text = extract_pdf_text(pdf_path)
        max_chunk_tokens = min(args.pdf_chunk_tokens, args.max_length)
        pdf_chunks.extend(
            (pdf_path, index, chunk)
            for index, chunk in enumerate(chunk_text(text, tokenizer, max_chunk_tokens), start=1)
        )
        print(f"Read {pdf_path}")

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    dtype = resolve_dtype(args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=dtype,
        low_cpu_mem_usage=True,
    ).to(device)
    model.eval()

    for index, (pdf_path, chunk_number, text) in enumerate(pdf_chunks, start=1):
        examples.append(
            {
                "kind": "text",
                "text": text,
                "messages_json": "",
            }
        )
        print(f"Generating Q&A for {pdf_path} (chunk {chunk_number}, {index}/{len(pdf_chunks)})")
        examples.extend(
            generate_qa_pairs(
                model,
                tokenizer,
                text,
                count=args.qa_per_chunk,
                device=device,
                source=pdf_path,
                chunk_number=chunk_number,
            )
        )

    raw = Dataset.from_list(examples)

    def prepare(example: dict[str, object]) -> dict[str, list[int]]:
        if example["kind"] == "text":
            encoded_text = tokenizer(
                str(example["text"]),
                add_special_tokens=True,
                truncation=True,
                max_length=args.max_length,
            )
            input_ids = encoded_text["input_ids"]
            return {
                "input_ids": input_ids,
                "attention_mask": encoded_text["attention_mask"],
                "labels": input_ids.copy(),
            }

        messages = json.loads(str(example["messages_json"]))
        assistant_index = next(
            (index for index, message in enumerate(messages) if message["role"] == "assistant"),
            None,
        )
        if assistant_index is None:
            raise ValueError("Each chat example must contain an assistant response")

        prefix = render_prompt(tokenizer, messages[:assistant_index])
        full_messages = messages
        if getattr(tokenizer, "chat_template", None):
            full = tokenizer.apply_chat_template(
                full_messages,
                tokenize=False,
                add_generation_prompt=False,
            )
        else:
            full = "\n".join(
                f"{message['role'].capitalize()}: {message['content']}"
                for message in full_messages
            )
        prefix_ids = tokenizer(prefix, add_special_tokens=False)["input_ids"]
        full_ids = tokenizer(full, add_special_tokens=False)["input_ids"][: args.max_length]
        labels = [-100] * min(len(prefix_ids), len(full_ids))
        labels.extend(full_ids[len(labels) :])
        return {
            "input_ids": full_ids,
            "attention_mask": [1] * len(full_ids),
            "labels": labels,
        }

    if len(raw) > 1 and args.test_size > 0:
        split = raw.train_test_split(test_size=args.test_size, seed=args.seed)
        tokenized = split.map(prepare, remove_columns=raw.column_names)
        train_dataset = tokenized["train"]
        eval_dataset = tokenized["test"]
    else:
        if args.test_size > 0:
            print("Only one training example; evaluation split disabled.")
        train_dataset = raw.map(prepare, remove_columns=raw.column_names)
        eval_dataset = None

    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation,
        learning_rate=args.learning_rate,
        fp16=args.dtype == "float16" or (args.dtype == "auto" and torch.cuda.is_available()),
        bf16=args.dtype == "bfloat16",
        gradient_checkpointing=True,
        logging_steps=10,
        eval_strategy="epoch" if eval_dataset is not None else "no",
        save_strategy="epoch",
        save_total_limit=2,
        seed=args.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            padding=True,
        ),
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    print(f"LoRA adapter saved to {output_dir}")
    if hub_repo_id is not None:
        trainer.model.push_to_hub(hub_repo_id, token=settings.hf_token or None)
        tokenizer.push_to_hub(hub_repo_id, token=settings.hf_token or None)
        print(f"LoRA adapter uploaded to https://huggingface.co/{hub_repo_id}")


if __name__ == "__main__":
    main()
