# Image descriptor

Upload a photo; the application finds the objects in it and writes a short description.

1. **Check the photo** (`images.py`): real JPEG, PNG or WebP content, size limits, turned upright.
2. **Find the objects** (`detection.py`): D-FINE small, 80 everyday objects, runs locally with ONNX. An object found twice (same kind, almost the same box) counts once.
3. **Build the prompt** (`prompts.py`): for example "2 cats, 2 remotes, 1 couch".
4. **Write the text** (`llm.py`): `gpt-oss-20b` through Groq's free API.

The language model receives only the list of objects, never the photo.

## Run it

You need [uv](https://docs.astral.sh/uv/) and a free [Groq key](https://console.groq.com/keys).

```bash
cp .env.example .env   # then add your key to .env
uv run image-descriptor-web
```

Open http://127.0.0.1:8000 and send a photo. To describe photos without the page:

```bash
uv run image-descriptor photo.jpg
```

The first run downloads the detector (42 MB) and checks its SHA-256 checksum.

| Setting in `.env` | Meaning | Default |
|---|---|---|
| `GROQ_API_KEY` | The key; never committed or logged | required |
| `LLM_MODEL` | The language model | `openai/gpt-oss-20b` |
| `LLM_BASE_URL` | Any OpenAI-compatible service | Groq |
| `MODELS_DIR` | Folder of the detector file | `models` |

The page also reads `HOST` (default `127.0.0.1`), `PORT` (default `8000`), `SECRET_KEY`
(random at every start if missing) and `VISITOR_IP_HEADER` (only behind a proxy: the header with
the visitor's address).

On the command line, choose how the language model is asked with `--prompt`: `simple`,
`strict` (rules against inventing), `examples` (model answers to imitate), `positions` (place
and size of each object) or `combined` (rules and positions, the default).

## How the page works

| Request | Answer |
|---|---|
| `GET /` | The chat page |
| `POST /photos` | The objects in the photo, and a signed ticket that holds them |
| `POST /descriptions` | The text for a ticket |
| `GET /health` | Whether the server is running |

Two steps let the page show the objects while the text is being written, and repeat only the
text if the language model is busy. The server stores no photo. The signature stops visitors
from sending their own text to the language model.

## Put it online

[`render.yaml`](render.yaml) describes a free web service on [Render](https://render.com):

1. In the Render dashboard choose **New > Blueprint** and connect this repository.
2. Paste your Groq key when Render asks for `GROQ_API_KEY`. Render creates `SECRET_KEY` itself.
3. Open the address that Render shows when the service is live.

Every push to `main` deploys again. The free server sleeps after 15 minutes without visitors; the
next visit then waits about a minute. It has a tenth of a processor, so one photo needs several
seconds.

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
uv run python -m image_descriptor.evaluation.run_prompts design
uv run python -m image_descriptor.evaluation.score_prompts
```

## Evaluate the descriptions

Uses 20 other photos and three styles, so that no photo helped to write the prompts.

```bash
uv run python -m image_descriptor.evaluation.run_prompts evaluation   # 60 requests, 7 minutes
uv run python -m image_descriptor.evaluation.chair                    # invented and missed objects
uv run python -m image_descriptor.evaluation.rate                     # score the texts yourself
uv run python -m image_descriptor.evaluation.score_ratings            # average of your scores
```

The rating page hides which prompt wrote each text. Results go to `reports/evaluation/`.

## Credits

- [D-FINE](https://github.com/Peterande/D-FINE), Apache 2.0;
  [ONNX file](https://huggingface.co/onnx-community/dfine_s_coco-ONNX) by onnx-community.
- [COCO](https://cocodataset.org) annotations, CC BY 4.0. The photos are downloaded, not included.
- [Instrument Sans](https://github.com/Instrument/instrument-sans) typeface, SIL Open Font License 1.1.
- Example photos on the page,
  all [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), at the reduced size of COCO:
  [umbrellas](https://www.flickr.com/photos/mattbannister/9546010205/) by Tower Ten Photography,
  [surfer](https://www.flickr.com/photos/magnera/8521689531/) by L.C.Nøttaasen and
  [flowers](https://www.flickr.com/photos/abbybatchelder/5484827300/) by abbybatchelder.
