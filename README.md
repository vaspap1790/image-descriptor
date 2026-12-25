# Image descriptor

Upload a photo; the application finds the objects in it and writes a short description.

1. **Check the photo** (`images.py`): real JPEG, PNG or WebP content, size limits, turned upright.
2. **Find the objects** (`detection.py`): D-FINE small, 80 everyday objects, runs locally with ONNX.
3. **Build the prompt** (`prompts.py`): for example "2 cats, 2 remotes, 1 couch".
4. **Write the text** (`llm.py`): `gpt-oss-20b` through Groq's free API.

The language model receives only the list of objects, never the photo.

## Run it

You need [uv](https://docs.astral.sh/uv/) and a free [Groq key](https://console.groq.com/keys).

```bash
cp .env.example .env   # then add your key to .env
uv run image-descriptor photo.jpg
```

The first run downloads the detector (42 MB) and checks its SHA-256 checksum.

| Setting in `.env` | Meaning | Default |
|---|---|---|
| `GROQ_API_KEY` | The key; never committed or logged | required |
| `LLM_MODEL` | The language model | `openai/gpt-oss-20b` |
| `LLM_BASE_URL` | Any OpenAI-compatible service | Groq |
| `MODELS_DIR` | Folder of the detector file | `models` |

Choose how the language model is asked with `--prompt`: `simple`, `strict` (rules against
inventing), `examples` (model answers to imitate), `positions` (place and size of each object)
or `combined` (rules and positions, the default).

## Check the code

```bash
uv run pytest
uv run ruff check
uv run mypy
```

## Compare the detectors

Uses 200 random COCO photos (`samples/coco_200.json`); results go to `reports/detectors.json`.

```bash
uv run scripts/export_nano.py
uv run python -m image_descriptor.evaluation.compare_detectors
```

## Compare the prompts

Asks every style about the same 20 photos (about 11 minutes, because of the free limit of 10
requests per minute). A stopped run continues where it was. Results go to `reports/prompts/`.

```bash
uv run python -m image_descriptor.evaluation.run_prompts
uv run python -m image_descriptor.evaluation.score_prompts
```

## Credits

- [D-FINE](https://github.com/Peterande/D-FINE), Apache 2.0;
  [ONNX file](https://huggingface.co/onnx-community/dfine_s_coco-ONNX) by onnx-community.
- [COCO](https://cocodataset.org) annotations, CC BY 4.0. The photos are downloaded, not included.
