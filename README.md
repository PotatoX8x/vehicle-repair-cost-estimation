# Vehicle Repair Cost Estimation

Web service for damage assessment of auction vehicles using computer vision.
The user uploads lot photos and the lot details. The service finds the
vehicle's parts and the damage on them, estimates the repair cost in US dollars
and gives a recommendation on whether to bid, written by a language model.

## Architecture

```
browser ──► API (FastAPI) ──► PostgreSQL      accounts, assessments, stage results,
             │       │                         cost estimates, cost catalogue
             │       └──────► SeaweedFS (S3)  photo files
             └─► Redis (Celery) ──► worker ──► vision models, repair cost
                                     │
                                     └─► advisor ──► recommendation (LLM), maintenance
```

- **API** (`src/api`) handles accounts, takes uploads, stores the photos,
  records the assessment, queues it and serves the results. It also serves the
  UI (`web/`, plain JS). It imports no ML libraries, so its image stays small.
- **Worker** (`src/worker/celery_app.py`) runs the pipeline stages with the
  vision models loaded and saves progress after each stage, so the UI can show
  it live. When the cost is done, it hands the assessment to the advisor.
- **Advisor** (`src/worker/advice_app.py`) writes the recommendation, so a slow
  language model never holds up the next car's photos. It also runs the
  maintenance schedule: it deletes expired assessments and fails runs that
  stopped making progress. It uses the worker's image but loads no vision model.
- **PostgreSQL** holds everything but the photo files. Alembic migrations
  (`src/db/migrations`) manage its schema.
- **SeaweedFS** stores the photo files through its S3 API.
- **Redis** is the Celery broker and keeps the API's rate-limit counters.
- **MLflow** receives a trace of every run: a span per stage, plus the
  language-model calls.

## Pipeline

| Stage | What it does | Code |
| --- | --- | --- |
| photos | Loads and decodes the stored photos | `src/pipeline/stages.py` |
| vehicle | Vehicle identity from the lot details | `src/pipeline/stages.py` |
| parts | Picks the subject vehicle, segments its parts, estimates which way it faces and names the parts | `src/vision/vehicle.py`, `parts.py`, `orientation.py` |
| damage | Segments damage and puts each damage on a part; merges all photos into one entry per part | `src/vision/damage.py` |
| cost | Prices the damaged parts against the cost catalogue | `src/cost/engine.py` |
| advice | Recommendation from the results and the registration rules | `src/advice/advisor.py` |

The runner (`src/pipeline/runner.py`) checks each stage's output against its
model in `src/domain/results.py`. The API serves results in the same models.

## Configuration

- `settings.yaml` configures the service. Each process validates it against
  `src/settings.py` when it starts, so an unknown key or a wrong value stops
  the process.
- `training.yaml` configures the datasets and the training experiments.
- `.env` holds the secrets and the Docker overrides (see `.env.example`).

## Run with Docker

Needs Docker and the model weights in `models/`:

- `parts.pt` and `damage.pt`, from the training pipeline (see
  [Train models](#train-models));
- `pretrained/yolo26s-seg.pt`, the off-the-shelf vehicle model:
  `python -c "from ultralytics.utils.downloads import attempt_download_asset as d; d('models/pretrained/yolo26s-seg.pt')"`;
- `pretrained/orient-anything/`, the orientation model (Orient Anything,
  weights CC BY 4.0): `python -m src.vision.orientation download`.

```bash
cp .env.example .env
docker compose up --build
```

The `migrate` service runs first: it brings the schema up to date and loads
the cost catalogue.

| URL | What |
| --- | --- |
| http://localhost:8000 | UI (API docs at `/docs`) |
| http://localhost:5000 | MLflow traces |
| http://localhost:8888 | SeaweedFS file browser |

For an NVIDIA GPU, run
`docker compose -f compose.yaml -f compose.gpu.yaml up --build`.

## Develop without Docker

```bash
docker compose up -d postgres redis seaweedfs

python -m venv .venv
.venv\Scripts\activate # Windows
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130 # or /whl/cpu
pip install --group dev

alembic -c pyproject.toml upgrade head
python -m src.cost seed

uvicorn --factory src.api.app:create_app --reload
celery -A src.worker.celery_app worker --loglevel=info --pool=solo
celery -A src.worker.advice_app worker -Q advice --loglevel=info --pool=solo
```

A change to the tables in `src/db` needs a migration:
`alembic -c pyproject.toml revision --autogenerate -m "What changed"`.

## Cost catalogue

The catalogue lives in PostgreSQL. It is loaded from one CSV file per table in
`costs/seed/`; rows refer to each other by code. Prices apply to vehicle scopes
(a segment, a make, a model, years or a trim), and the most specific matching
scope wins. The prices in `costs/seed/` are placeholders.

```bash
python -m src.cost seed # apply edited files
python -m src.cost seed --prune # also delete rows the files no longer list
```

## Train models

One pipeline trains the part model and the damage model from `training.yaml`.
It runs four stages: `prepare` → `train` → `validate` → `promote`. The last
stage copies the weights to `models/<output>.pt`, with a model card.

```bash
python -m src.training list # datasets and experiments
python -m src.training run panels-yolo26s # prepare, train, validate
python -m src.training run panels-yolo26s --stages promote # make it the served model
python -m src.training report # compare runs
```

- `carpanels` needs a Roboflow API key in `.env` (`ROBOFLOW_API_KEY`).
- `carparts` downloads by itself.
- `cardd` needs access from [the CarDD authors](https://cardd-ustc.github.io/).
  Put `CarDD_release` in `data/downloads/`, or set `CARDD_PATH`.

## Datasets

**CarDD** (damage model):

```bibtex
@article{CarDD,
    author={Wang, Xinkuang and Li, Wenjing and Wu, Zhongcheng},
    journal={IEEE Transactions on Intelligent Transportation Systems}, 
    title={CarDD: A New Dataset for Vision-Based Car Damage Detection}, 
    year={2023},
    volume={24},
    number={7},
    pages={7202-7214},
    doi={10.1109/TITS.2023.3258480}
}
```

**Car Part Detection with Damage Part** (part model), CC BY 4.0, v2:
https://universe.roboflow.com/car-damaged-detection-e66m0/car-part-detection-with-damage-part

```bibtex
@misc{ car-part-detection-with-damage-part_dataset,
  title = { Car-Part-Detection-with-Damage-Part Dataset },
  type = { Open Source Dataset },
  author = { Car Damaged Detection },
  howpublished = { \url{ https://universe.roboflow.com/car-damaged-detection-e66m0/car-part-detection-with-damage-part } },
  url = { https://universe.roboflow.com/car-damaged-detection-e66m0/car-part-detection-with-damage-part },
  journal = { Roboflow Universe },
  publisher = { Roboflow },
  year = { 2023 },
  month = { aug },
  note = { visited on 2026-11-25 },
}
```

**Carparts segmentation** (part model with sided labels):

```bibtex
@misc{ car-seg-un1pm_dataset,
  title = { car-seg Dataset },
  type = { Open Source Dataset },
  author = { Gianmarco Russo },
  howpublished = { \url{ https://universe.roboflow.com/gianmarco-russo-vt9xr/car-seg-un1pm } },
  url = { https://universe.roboflow.com/gianmarco-russo-vt9xr/car-seg-un1pm },
  journal = { Roboflow Universe },
  publisher = { Roboflow },
  year = { 2023 },
  month = { nov },
  note = { visited on 2026-11-24 },
}
```

## Tests and lint

```bash
pytest
ruff check .
```

The tests need no GPU, weights or running services. The migration tests need a
PostgreSQL database they may empty, and are skipped without one:

```bash
TEST_DATABASE_URL=postgresql+psycopg://vrce:vrce@127.0.0.1:5432/vrce_test pytest tests/test_migrations.py
```
