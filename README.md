<img src="src/image_descriptor/web/static/icon.svg" alt="" width="96">

# Glimpse: image descriptor

[![checks](https://github.com/vaspap1790/image-descriptor/actions/workflows/checks.yml/badge.svg)](https://github.com/vaspap1790/image-descriptor/actions/workflows/checks.yml)

Send a photo; Glimpse marks the everyday objects in it and writes a short description.

**Try it: <https://glimpse-l4q8.onrender.com>** (the free server sleeps when nobody uses it, so the
first visit may wait about a minute)

![The chat page: a photo with its objects marked, their names and the description](docs/page.png)

## How it works

```mermaid
flowchart LR
    A[Photo] --> B[Check<br>images.py]
    B --> C[Find objects<br>detection.py<br>D-FINE small]
    C --> D[Build prompt<br>prompts.py]
    D --> E[Write text<br>llm.py<br>gpt-oss-20b]
    E --> F[Description]
```

1. **Check the photo:** real JPEG, PNG or WebP content, size limits, turned upright.
2. **Find the objects:** D-FINE small knows 80 everyday objects and runs locally with ONNX. An
   object found twice (same kind, almost the same box) counts once.
3. **Build the prompt:** the objects and roughly where they are, for example "2 cats: on the left".
4. **Write the text:** `gpt-oss-20b` through Groq's free API.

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

The page also reads:

| Setting | Meaning | Default |
|---|---|---|
| `HOST`, `PORT` | Where the page is served | `127.0.0.1`, `8000` |
| `SECRET_KEY` | Signs the detected objects | random at every start |
| `VISITOR_IP_HEADER` | Only behind a proxy: the header with the visitor's address | none |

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

One photo is examined at a time and up to four wait; after that the page asks the visitor to try
again. Each visitor may send 10 photos in 10 minutes.

## Put it online

[`render.yaml`](render.yaml) describes a free web service on [Render](https://render.com):

1. In the Render dashboard choose **New > Blueprint** and connect this repository.
2. Paste your Groq key when Render asks for `GROQ_API_KEY`. Render creates `SECRET_KEY` itself.
3. Open the address that Render shows when the service is live.

Every push to `main` deploys again. The free server sleeps after 15 minutes without visitors; the
next visit then waits about a minute. It has a tenth of a processor, so one photo needs several
seconds.

## Project structure

| Path | Content |
|---|---|
| `src/image_descriptor/` | The steps above, settings (`config.py`), errors, and `factory.py`, which connects the real parts |
| `src/image_descriptor/web/` | Flask application, visitor limit, photo queue, signed tickets and the page |
| `src/image_descriptor/evaluation/` | Experiments that compare detectors and prompts |
| `samples/`, `reports/` | The labelled photo list, and the results of the experiments |
| `scripts/export_nano.py` | Creates the smaller detector for the comparison |
| `tests/` | Tests; they need no key, model file or internet |

The detector, the language model and the prompt are passed into `ImageDescriber`, so each can be
replaced without changing the others.

## Check the code

```bash
uv run pytest
uv run ruff check
uv run ruff format --check
uv run mypy
```

GitHub runs the same checks on every push.

## Results

Prompts, on 20 photos that were not used to write them (scores from 1 to 5 by one person, on 10 of
the photos):

| Prompt | Objects that are not there | Clarity | Coherence | Accuracy |
|---|---|---|---|---|
| Simple | 16.0% | 3.5 | 3.1 | 2.4 |
| Strict | 10.4% | 3.7 | 2.9 | 3.0 |
| **Combined** (used) | 10.4% | 3.9 | 3.2 | 3.5 |

Detectors, on 200 photos with a threshold of 0.5:

| Detector | Precision | Recall | F1 |
|---|---|---|---|
| D-FINE nano | 71.4% | 56.5% | 0.631 |
| **D-FINE small** (used) | 71.0% | 62.5% | 0.665 |

Both were measured before objects found twice were joined, so a new run gives slightly different
numbers.

## Known limits

- Only 80 kinds of object are known, and one with two very different boxes still counts twice.
- The language model cannot see colours, actions or how the objects relate, and sometimes guesses.
- The free Groq plan allows 100 descriptions a day.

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
