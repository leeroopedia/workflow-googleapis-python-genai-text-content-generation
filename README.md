# Gemini Text Content Generation

> Generate text with Google's Gemini models using the GenAI Python SDK — sync, async, and streaming.

## Overview

### What is this?

A ready-to-use workflow for generating text content with Google Gemini models. It wraps the official Google GenAI Python SDK into a clean, modular structure so you can go from a text prompt to a generated response in a few lines of code.

### Why use this?

The raw GenAI SDK is flexible but low-level — you need to manually wire up client initialization, content formatting, configuration, and response parsing every time. This workflow provides:

- **A single entry-point script** that handles the full pipeline from prompt to output.
- **Modular components** (client factory, content builder, generator, stream handler) you can import and compose in your own applications.
- **YAML-based configuration** so you can version-control generation settings and switch between experiments.
- **Four execution modes** — sync, async, streaming, and async-streaming — behind a consistent API.

### When to use this?

Use this workflow when you need to:

- Call a Gemini model to produce text from a text prompt.
- Build a CLI tool, backend service, or batch job around Gemini text generation.
- Experiment with different generation parameters (temperature, top-p, system instructions, JSON output).

**Example use cases:**
- Question answering and information retrieval
- Text summarization and rewriting
- Creative writing (stories, poems, marketing copy)
- Code generation and explanation
- Structured data extraction (JSON output mode)

---

## Quick Start

### Prerequisites

- Python 3.10+
- A Google API key ([get one here](https://aistudio.google.com/apikey)) **or** a Google Cloud project with Vertex AI enabled

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-googleapis-python-genai-text-content-generation.git
cd workflow-googleapis-python-genai-text-content-generation
pip install -r requirements.txt
```

### Set your API key

```bash
export GOOGLE_API_KEY="your-api-key"
```

### Basic Usage

```bash
# Simple text generation
python scripts/generate.py "What is the capital of France?"

# Streaming output (text appears as it is generated)
python scripts/generate.py "Write a short story about a robot" --stream

# With a system instruction
python scripts/generate.py "Hello" --system-instruction "You are a pirate. Respond in pirate speak."

# Low temperature for deterministic output
python scripts/generate.py "What is 2+2?" --temperature 0.0

# Use a YAML config file
python scripts/generate.py "Explain quantum computing" --config config/default.yaml

# Async generation
python scripts/generate_async.py "Explain photosynthesis" --stream
```

---

## Project Structure

```
workflow-googleapis-python-genai-text-content-generation/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default generation parameters
├── src/
│   ├── __init__.py
│   ├── client/
│   │   ├── __init__.py
│   │   └── client_factory.py     # Client initialization (API key or Vertex AI)
│   ├── content/
│   │   ├── __init__.py
│   │   └── content_builder.py    # Structured content/prompt assembly
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── generator.py          # Sync/async generation with optional streaming
│   │   └── stream_handler.py     # Stream chunk collection and real-time printing
│   └── config/
│       ├── __init__.py
│       └── generation_config.py  # YAML-loadable generation config wrapper
├── scripts/
│   ├── generate.py               # CLI entry point (sync)
│   └── generate_async.py         # CLI entry point (async)
├── examples/
│   ├── basic_generation.py       # Minimal generation example
│   ├── streaming_generation.py   # Real-time streaming example
│   ├── configured_generation.py  # Temperature, system instruction, JSON output
│   └── content_builder_example.py# Multi-part prompt construction
└── tests/
    ├── test_generation_config.py
    └── test_content_builder.py
```

**Why this structure?** The workflow maps directly to the five steps of Gemini text generation: client initialization → content preparation → configuration → generation → response processing. Each step lives in its own module so you can swap or extend individual pieces without touching the rest.

---

## Configuration

Generation behavior is controlled via `GenerationConfig`, which can be created in code or loaded from a YAML file.

### YAML format

```yaml
model: "gemini-2.0-flash"

generation:
  temperature: 1.0
  top_p: 0.95
  top_k: 40
  max_output_tokens: 8192
  candidate_count: 1
  # system_instruction: "You are a helpful assistant."
  # response_mime_type: "application/json"
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `temperature` | Controls randomness (0.0 = deterministic, 2.0 = very creative) | Model default |
| `top_p` | Nucleus sampling — considers tokens whose cumulative probability reaches this value | Model default |
| `top_k` | Only sample from the top-k most likely tokens | Model default |
| `max_output_tokens` | Maximum number of tokens in the response | Model default |
| `candidate_count` | Number of response candidates to generate | `1` |
| `system_instruction` | System-level prompt guiding model behavior | None |
| `stop_sequences` | Strings that stop generation when produced | None |
| `response_mime_type` | Set to `application/json` for structured JSON output | None |
| `response_schema` | JSON Schema constraining structured output shape | None |

---

## Detailed Usage

### Using the Python API directly

```python
from src.client.client_factory import create_client
from src.config.generation_config import GenerationConfig
from src.generation.generator import TextGenerator

client = create_client()  # reads GOOGLE_API_KEY from env
generator = TextGenerator(client, model="gemini-2.0-flash")

# Simple generation
response = generator.generate("Explain gravity in simple terms.")
print(response.text)

# With configuration
config = GenerationConfig(temperature=0.3, system_instruction="Be concise.")
response = generator.generate("What is machine learning?", config=config)
print(response.text)

# Streaming
for chunk in generator.generate_stream("Tell me a joke."):
    print(chunk.text, end="", flush=True)
```

### Async usage

```python
import asyncio
from src.client.client_factory import create_client
from src.generation.generator import TextGenerator

async def main():
    client = create_client()
    generator = TextGenerator(client, model="gemini-2.0-flash")

    response = await generator.agenerate("What is Python?")
    print(response.text)

    # Async streaming
    async for chunk in generator.agenerate_stream("Write a haiku."):
        print(chunk.text, end="", flush=True)

asyncio.run(main())
```

### Structured JSON output

```python
from src.config.generation_config import GenerationConfig

config = GenerationConfig(
    response_mime_type="application/json",
    response_schema={
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "population": {"type": "integer"},
        },
        "required": ["name", "population"],
    },
    temperature=0.0,
)
response = generator.generate("Tell me about Paris.", config=config)
# response.text is valid JSON: {"name": "Paris", "population": 2161000}
```

### Vertex AI authentication

```bash
export GOOGLE_GENAI_USE_VERTEXAI=true
export GOOGLE_CLOUD_PROJECT=my-project-id
export GOOGLE_CLOUD_LOCATION=us-central1

python scripts/generate.py "Hello from Vertex AI"
```

Or pass flags directly:

```bash
python scripts/generate.py "Hello" --vertexai --project my-project --location us-central1
```

---

## Workflow Steps

This workflow implements the five-step Gemini text generation pipeline:

| # | Step | Module | Description |
|---|------|--------|-------------|
| 1 | Client Initialization | `src/client/` | Create a `genai.Client` with API key or Vertex AI credentials |
| 2 | Content Preparation | `src/content/` | Format prompts as strings or structured `Content` objects |
| 3 | Generation Configuration | `src/config/` | Set temperature, system instruction, JSON mode, etc. |
| 4 | Content Generation | `src/generation/generator.py` | Call `generate_content` or `generate_content_stream` |
| 5 | Response Processing | `src/generation/stream_handler.py` | Extract text, collect streamed chunks, inspect token usage |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Syntax Check

```bash
python -m py_compile src/client/client_factory.py
python -m py_compile src/content/content_builder.py
python -m py_compile src/config/generation_config.py
python -m py_compile src/generation/generator.py
python -m py_compile src/generation/stream_handler.py
```

---

## References

- [Google GenAI Python SDK](https://github.com/googleapis/python-genai)
- [Gemini API Documentation](https://ai.google.dev/gemini-api/docs)
- [Vertex AI Generative AI Documentation](https://cloud.google.com/vertex-ai/generative-ai/docs/learn/overview)

---

## License

Apache-2.0
