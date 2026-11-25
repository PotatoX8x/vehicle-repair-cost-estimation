# Vehicle Repair Cost Estimation

Web service for damage assessment of auction vehicles using computer vision.
The user uploads lot photos and the lot details, and the service finds the
vehicle parts and the damage on them, estimates the repair cost and gives
an LLM recommendation.

## Architecture

```
browser ──► API (FastAPI) ──► PostgreSQL      assessments, photos, stage results
             │       └──────► SeaweedFS (S3)  photo files
             └─► Redis (Celery) ──► worker ──► vehicle, part, orientation and damage models, later cost / LLM
```

- **API** (`src/api`) validates uploads, stores photos, records the assessment,
  queues it and serves results. It imports no ML libraries (a test enforces
  this), so its image installs only the `api` dependency group.
- **Worker** (`src/worker`, `src/pipeline`) runs the stages in order and commits
  progress after each one, so the UI can show it live. On every photo it first
  picks the subject vehicle (the large, central one) with an off-the-shelf COCO
  model; the part and damage models only look at that vehicle, so cars parked
  around it are ignored, and a car small in the frame is cropped and seen at a
  higher resolution.
- **UI** (`web/`) is plain JS served by the API: new assessment form, result page
  with part overlays, history.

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

Open http://localhost:8000. The API docs are at http://localhost:8000/docs and the
SeaweedFS file browser at http://localhost:8888.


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

uvicorn --factory src.api.app:create_app --reload
celery -A src.worker.celery_app worker --loglevel=info --pool=solo
```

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
python -m src.training run parts-yolo26s # prepare, train, validate
python -m src.training run parts-yolo26s --epochs 3 --set fraction=0.1 # quick check
python -m src.training run parts-yolo26s --force train # retrain, keep the dataset
python -m src.training run parts-yolo26s --stages promote # make it the served model
python -m src.training report # compare runs: runs/train/report.md
```

- `carpanels` (Roboflow, 21 part classes without sides, damaged cars) is the
  served part model's dataset. It needs a free Roboflow API key in `.env`
  (`ROBOFLOW_API_KEY`); the export is downloaded once.
- `carparts` (Ultralytics, 23 part classes with sides) downloads by itself.
  Its experiments train without horizontal flips, because a mirrored photo
  would keep the label `front_left_door` on what is now the right door.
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
