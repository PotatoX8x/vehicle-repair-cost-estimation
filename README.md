# Vehicle Repair Cost Estimation

Web service for damage assessment of auction vehicles using computer vision.
The user uploads lot photos and the lot details, and the service finds the
vehicle parts and the damage on them, estimates the repair cost and gives
an LLM recommendation.

## Architecture

```
browser ──► API (FastAPI) ──► PostgreSQL      accounts, assessments, photos, stage results,
             │       │                         cost estimates, cost catalogue
             │       └──────► SeaweedFS (S3)  photo files
             └─► Redis (Celery) ──► worker ──► vehicle, part, orientation and damage models,
                                     │          repair cost
                                     └─► advisor ──► recommendation (LLM), hourly purge,
                                                     failing stalled runs
```

- **API** (`src/api`) validates uploads, stores photos, records the assessment,
  queues it and serves results. It imports no ML libraries (a test enforces
  this), so its image installs only the `api` dependency group. Every
  assessment belongs to the account that made it (see [Accounts](#accounts)).
- **Worker** (`src/worker`, `src/pipeline`) runs the stages in order and commits
  progress after each one, so the UI can show it live. On every photo it first
  picks the subject vehicle (the large, central one) with an off-the-shelf COCO
  model; the part and damage models only look at that vehicle, so cars parked
  around it are ignored, and a car small in the frame is cropped and seen at a
  higher resolution. After the cost estimate it queues the assessment for the
  advisor. Each stage's output is checked against its model in
  `src/domain/results.py` before the next stage sees it; the API serves
  results in the same models, so the OpenAPI schema documents them.
- **Advisor** (`src/worker/advice_app.py`) writes the recommendation, so a slow
  language model never holds up the next car's photos, and once an hour deletes
  expired data. It runs on the worker's image but loads no vision model.
- **Failures** are contained by the `jobs` block in `settings.yaml`. A job past
  `time_limit` fails its assessment. A job delivered `max_attempts` times (each
  time the worker died running it) fails at the step it kept stopping in. Every
  5 minutes the advisor fails queued or running assessments with no progress
  for `stale_after_minutes`, as when a job was lost. A failed or finished
  assessment can be run again through the API (`POST /api/v1/assessments/{id}/rerun`),
  on its stored photos and the current cost catalogue.
- **UI** (`web/`) is plain JS served by the API: sign-in, new assessment form,
  result page with part overlays and the repair cost, history.
- **Database** schema is managed by Alembic migrations (`src/db/migrations`).
- **Settings** (`settings.yaml`) are checked against typed models
  (`src/settings.py`) when a process starts, and every default lives there. An
  unknown key, a value of the wrong type or a part kind the code does not know
  stops the process with the key's path. The API version is the one in
  `pyproject.toml`.

## Run with Docker

Needs Docker and four model weights in `models/`:

- `parts.pt` and `damage.pt`, written by the training pipeline (see
  [Train models](#train-models)): `python -m src.training run panels-yolo26s --stages promote`
  and the same for `damage-yolo26s`;
- `pretrained/yolo26s-seg.pt`, the off-the-shelf vehicle model. Training
  downloads it; without training:
  `python -c "from ultralytics.utils.downloads import attempt_download_asset as d; d('models/pretrained/yolo26s-seg.pt')"`;
- `pretrained/orient-anything/`, the orientation model that names what part
  labels leave open (the side, which wheel): `python -m src.vision.orientation download`
  (Orient Anything base, weights CC BY 4.0).

```bash
cp .env.example .env
docker compose up --build
```

Before the API and the worker start, the `migrate` service brings the database
schema up to date and makes the cost catalogue equal the files in
`costs/seed/`.

Open http://localhost:8000. The API docs are at http://localhost:8000/docs, the
SeaweedFS file browser at http://localhost:8888 and the MLflow traces at
http://localhost:5000. Every port is bound to this machine only. `API_BIND=0.0.0.0`
in `.env` opens the API to the network. Without HTTPS, the session cookie then
crosses it in clear text.

The worker runs on CPU by default. For an NVIDIA GPU:

```bash
docker compose -f compose.yaml -f compose.gpu.yaml up --build
```

## Develop without Docker

Run only the infrastructure in Docker and the Python code locally:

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

Windows has no prefork pool, so these commands use `--pool=solo`, which cannot
enforce `jobs.time_limit`. The advisor's maintenance schedule (the hourly purge,
and failing runs with no progress) needs `-B` as well, which Celery does not
support on Windows. Under Docker the workers use a one-process prefork pool with
both.

A change to the models in `src/db` needs a migration:

```bash
alembic -c pyproject.toml revision --autogenerate -m "What changed"
```

## Accounts

Everything but the health check, the reference lists and signing in needs an
account: an email and a password of at least 8 characters, created on the
sign-in page. Passwords are hashed with scrypt from the Python standard
library. Signing in sets an HttpOnly cookie holding a random token; the
database keeps only the token's SHA-256, and signing out deletes it. Each user
sees, and may delete, only their own assessments; anyone else's answer as not
found. The `auth` block in `settings.yaml` sets how long a session lasts, the
scrypt cost and whether the cookie is HTTPS-only (turn that on when the site is
served over HTTPS).

At most two password hashes run at once per API process, as each takes about
128 MiB. A sign-in that waits more than 10 seconds for its turn is answered 503
with `Retry-After`. Signing in with an unknown email takes as long as with a
known one. Signing up still says when an email is taken. Every API route is rate
limited per address (`api.rate_limit`); the health check is not.

Assessments are kept for the days `retention.days` gives (30): the advisor
deletes older ones every hour, photo files included, along with expired
sessions. Deleting an assessment from its page does the same at once.

## Repair cost

The worker prices the damaged parts against the cost catalogue in PostgreSQL.
All amounts are US dollars.

The damage of all photos is first merged into one entry per part:

- Each damage type keeps its own share of the part. Separate damages of one
  type in one photo add up (three dents of 10% cover 30%), while overlapping
  outlines of one damage count once; across photos the largest share counts,
  so a dent seen from two angles counts once.
- Same-named pieces that touch each other are one part, and so are all the
  pieces of a part the car has one of (a hood, or a bumper at each end). A
  panel found in pieces is measured as a whole. Lights and windows are made of units
  (the two halves of a rear light, a door's glass and the fixed glass behind
  it): those are measured unit by unit, and the part takes the share of the
  unit the damage covers most.
- Same-named pieces apart from each other are separate parts: the two
  headlights seen from the front under a partial name, or a far-side part
  named like the near one. Of fully named parts, the near one is the part
  the name stands for: the largest, as a far-side part is mostly hidden by
  the car. A part the frame cuts may look smaller; it is the near one when
  it also lies furthest towards its side of the car, which the photo's
  orientation tells, except near a straight side view, where the car's width
  hardly shows. The others count towards the high total only, as one line.
- A light or window whose pieces touch only in a chain may be more than one
  part: two rear lights and a light bar between them look like one light of
  three units. It counts once in full and once more towards the high total
  only, so a light is never counted twice in the low total. Lights named by
  their position in a rear view are not counted again: the light bar there
  joins one of two lights the photo already tells apart.
- A photo in which the part runs out of the frame is used for its share only
  when no photo shows the part whole.
- A part a photo could not name fully ("rear door") is folded into the one
  named part it can be ("rear left door"), never into a part that the same
  photo shows apart from it. When it could be several, it stays a line of its
  own that counts towards the high total only.
- Two parts one photo shows under the same partial name (both headlights
  from the front, side unknown) stay two lines. When a photo elsewhere names
  one of them ("left headlight"), either could be it, so both count towards
  the high total only. Another front photo shows the same headlights again,
  so of all the headlights the photos show, only as many as one photo shows
  count in full. They are picked rank by rank: the dearest headlight of any
  photo, then the dearest second headlight of any photo, so the worst damage
  seen is priced and one headlight seen twice is not. The rest count towards
  the high total only.

Then:

1. Each damage type on a part picks an action through the **damage rules**,
   by how much of the part it covers: refinish, light repair (on glass, lamps
   and wheels: polishing or refurbishing), heavy repair or replace. The most
   severe action on a part wins. Damage with no rule for the part (a broken
   lamp found on a door) is listed but not priced.
2. The action is priced from the catalogue rows for the vehicle: the part
   price from the cheapest to the dearest available quality (aftermarket,
   used, OEM), the labour hours at the body or paint rate, and paint materials
   for painted panels. When a repair would cost more than replacing the part,
   or cannot be priced, the part is replaced.
3. **Allowances** add damage the photos cannot show, from the lot details:
   deployed airbags, frame damage, a car that does not run.
4. The total is a range. Damage detected with low confidence counts towards the
   high end only: when it would need more work than the confident damage on
   the same part, a second line adds the difference to the high end. The ratio
   to the retail value hints at a total loss.

Catalogue rows apply to a **vehicle scope** (`vehicle_scopes.csv`): a segment
(economy, mid, premium, luxury, found from the make or model in
`make_segments.csv`), a make, a model, a range of years, a trim ("amg line"),
or a mix of these. Make, model and trim may list alternatives separated by
`|` ("a class|a|a220"); a model matches the start of the lot's model word by
word, and a trim matches whole words. A scope names at least one of these.
For a given car the most specific matching scope wins: trim, then years, then
model, then make, then segment; a row without a scope applies to any car. So a Tesla Model 3 gets its own windscreen price and the general
premium prices for everything else.

- A **variant** names a version of a part that cars of one scope may or may
  not have (halogen or LED headlights). The lot does not say which, so the
  price spans all of them.
- A quality without a row is not available for the scope; a part without any
  row for the car is reported as hard to source, never priced at zero.
- A scope's **import markup** raises its own part prices (quoted in the US,
  before shipping and customs); prices from other scopes that apply to the
  same car are left as they are. A price's **lead time** says how long the
  part takes to arrive.

Each estimate is stored as rows (`cost_estimates`, `cost_lines`) with the
amounts copied, so later price changes never alter it. The rows are the only
copy: the API and the recommendation read the estimate from them
(`src/cost/records.py`).

The catalogue is loaded from one CSV file per table in `costs/seed/`. Rows refer
to each other by code, and every amount cites a row of `price_sources.csv`.
Rows with `valid_from` keep their history: a new price is a new row with a
later date. To apply edited files:

```bash
python -m src.cost seed # or: docker compose run --rm migrate
python -m src.cost seed --prune # also delete rows the files no longer list
```

Without `--prune`, rows the files no longer list stay in the database and are
reported. With it they are deleted: estimates already made keep their amounts
but lose the link to the rule or allowance that priced them, so pruning is
never done on start-up. The import validates every row first and reports problems by file and
line: unknown columns, extra cells, references to rows the files do not list,
allowance values the lot can never have, and two scopes that can match the
same car when neither is more specific (overlapping years, "3" and "3 series",
trims where one holds the other or they overlap, such as "amg" and "amg
line" or "amg line" and "line night"). Nothing is written while any problem
remains. Other trims ("amg line" and "night edition") are allowed; for a car
whose trim names both, a row both scopes have is taken from the first by
code, and the line says so. The
prices in `costs/seed/` are placeholders.

Part kinds (`rear_light`) and damage types (`broken_lamp`) are codes; the labels
the UI shows are in `settings.yaml`, next to the model classes. How each kind is
placed and named (by side, by end, from which face of the car) is a table in
`src/domain/parts.py`; a kind missing from it is refused when the settings
load. After importing, `seed` checks that every kind and damage type of
`settings.yaml` has its catalogue rows (`src/cost/coverage.py`).
If one is missing it exits with an error, so the API and the workers, which wait
for the `migrate` service, do not start with parts they cannot price.

## Recommendation

The last stage says whether the lot is worth bidding on: a verdict
(reasonable, caution, avoid), reasons, risks, registration notes, likely
hidden damage and a checklist before bidding. A language model writes it from
the service's own results: the lot details, the damage found, the repair
estimate and the rules that apply to the lot. The lot description goes in separately, marked as data, and the VIN,
lot number and link are not sent. The model explains but does not price. An
answer that holds a number the facts do not, or a registration note citing a
rule it was not given, is rejected and asked for once more. If no acceptable
answer comes, or no model is set up, the card shows a template summary of the
numbers and the title and registration rules, with no verdict.

The rules live in `costs/seed/advice_rules.csv` and load with the catalogue
(`python -m src.cost seed`). Each rule belongs to the country the car is
registered in and has a topic: what a US title means, what registration needs,
how customs are charged, or what a lot flag warns of. A rule applies to every
lot of its country, or only when a lot field takes one of its values
(`title_type` = `junk|parts_only`, `damage` = `water_flood`; the same
conditions as hidden allowances, plus `odometer_status`). Each rule has its
source and the date it was last checked against it. The recommendation stores
the rules it was given, and the card links each registration note to its
source.

## Tracing

The worker sends an MLflow trace of every assessment to the `mlflow` service
(experiment `assessments`, UI at http://localhost:5000). The trace has a span
per stage. Under the recommendation it shows each model call with the messages
sent, the answer, the tokens used and the cost, followed by the grounding check
that accepted or rejected it. Traces are tagged with the assessment id. Large
stage outputs appear as their keys and size only; the full results stay in
the database. Traces are sent in the background, so if the tracking server is
down, the traces are lost but the assessments still complete. The `tracing`
block in `settings.yaml` sets the server and the experiment; remove it to turn
tracing off.

## Train models

One pipeline trains both the part model and the damage model; what to train is
described in [training.yaml](training.yaml):

- **datasets**: where the data comes from (`url` or local `path`, folder or
  archive), its format (`yolo` or `coco`), and how its classes are renamed,
  merged or dropped;
- **experiments**: a pretrained checkpoint (`yolo26s-seg.pt`, `yolo11s-seg.pt`,
  …) fine-tuned on a dataset with given Ultralytics arguments. `templates` hold
  what a group of experiments shares.

Stages: `prepare` (fetch and convert to the YOLO layout) → `train` → `validate`
(scores on `test`, confidence threshold tuned on `val`) → `promote` (copy the
weights to `models/<output>.pt` with a model card). Each stage is skipped when
its output exists.

```bash
python -m src.training list # datasets and experiments
python -m src.training run panels-yolo26s # prepare, train, validate
python -m src.training run panels-yolo26s --epochs 3 --set fraction=0.1 # quick check
python -m src.training run panels-yolo26s --force train # retrain, keep the dataset
python -m src.training run panels-yolo26s --stages promote # make it the served model
python -m src.training report # compare runs: runs/train/report.md
```

- `carpanels` (Roboflow, 21 part classes without sides, damaged cars) is the
  served part model's dataset. It needs a free Roboflow API key in `.env`
  (`ROBOFLOW_API_KEY`); the export is downloaded once.
- `carparts` (Ultralytics, 23 part classes with sides) downloads by itself.
  Its experiments train without horizontal flips, because a mirrored photo
  would keep the label `front_left_door` on what is now the right door. Their
  classes do not match `vision.parts`, so they promote to `parts_sided.pt`.
- `cardd` needs access from [the CarDD authors](https://cardd-ustc.github.io/);
  put the extracted `CarDD_release` folder in `data/downloads/` or set `CARDD_PATH`.
- Every run records its arguments, the dataset fingerprint and library
  versions (`runs/train/<experiment>/run.json`), and its scores per class
  (`metrics.json`).
- The service serves `models/parts.pt` and `models/damage.pt` (`vision.parts`
  and `vision.damage` in `settings.yaml`). Classes there are listed by their
  name in the weights, so a retrained model with the same class names can be
  promoted without touching the settings; `conf` comes from the model card
  (`models/<output>.json`, tuned on `val`).

## Datasets

The training pipeline fetches or reads
the datasets from `data/`.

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

With the packages from [Develop without Docker](#develop-without-docker)
installed, the tests need no GPU, no weights and no running services: they use SQLite in
memory, an in-memory file store and a stub segmenter.

The migration tests need a PostgreSQL database they may empty, and are skipped
without one:

```bash
TEST_DATABASE_URL=postgresql+psycopg://vrce:vrce@127.0.0.1:5432/vrce_test pytest tests/test_migrations.py
```
