PicoAI

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000

## Fine-tune a LoRA adapter

The training script adds a small, trainable LoRA adapter to the configured base model.
By default, it reads every `.json` and `.jsonl` file under `data/`. Pass `--dataset`
repeatedly to select only named files; names, stems, and relative paths are accepted:

```bash
# Train on every JSON/JSONL file under data/
python scripts/train_lora.py --output-dir adapters/pico-lora

# Train only on these files
python scripts/train_lora.py \
  --dataset angular.jsonl \
  --dataset react.json \
  --output-dir adapters/web-frameworks
```

Datasets may use either of these formats:

```json
{"messages":[{"role":"system","content":"You are Pico."},{"role":"user","content":"Question"},{"role":"assistant","content":"Answer"}]}
```

or:

```json
{"instruction":"Question","input":"Optional context","output":"Answer"}
```

PDF training is opt-in. Pass `--pdf-dir` to recursively read PDFs in a folder,
train on extracted text, and generate Q&A pairs locally with the base model:

```bash
python scripts/train_lora.py \
  --pdf-dir data \
  --output-dir adapters/pico-lora
```

To combine JSON/JSONL files with PDFs, pass `--pdf-dir` too. Scanned PDFs without
an embedded text layer need OCR before training. Generated Q&A may be inaccurate;
validate the trained adapter against the source documents before relying on it.

Use `--help` to see data selection, training, PDF chunking, and Q&A options.

After training, enable the adapter in `.env`:

```bash
ADAPTER_PATH=adapters/pico-lora
```

Restart the API to load the adapter. The adapter contains only the LoRA weights;
`MODEL_ID` must point to the same base model used during training.
`ADAPTER_PATH` is a local directory (relative paths are resolved from the
directory where you start the API) and must contain `adapter_config.json` and
`adapter_model.safetensors` or `adapter_model.bin`. If you see a Hugging Face
401 for this path, verify that the directory exists there or set an absolute
path in `.env`.

## Live lookup for freshness-sensitive questions

Questions containing terms such as `latest`, `current`, `newest`, `recent`,
`today`, or `released` trigger a live lookup. Version/release questions for
Angular, Angular CLI, React, React Native, Vue, Svelte, TypeScript, Next.js, and
Vite use their package's npm registry metadata directly for a stable version and
publish date. Other freshness-sensitive questions use Tavily; Pico receives
search sources and is instructed to cite them, distinguish publication dates
from release dates, and report uncertainty instead of guessing when evidence is
insufficient or sources disagree. Stable questions do not trigger a web request.

Set `TAVILY_API_KEY` in `.env` for local development or in your hosting
platform's secret settings. Non-npm freshness-sensitive questions are sent to
Tavily for search. If the key is missing, the lookup fails, or no sources are
returned, Pico reports that it could not verify the answer rather than falling
back to its potentially stale model knowledge.