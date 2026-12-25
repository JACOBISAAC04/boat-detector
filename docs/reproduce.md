# Reproduce the numbers

Run everything from the repo folder. The splits and results are already in the repo, so these commands write to `data/`, which git ignores.

## Tests

```
docker build --target test -f service/Dockerfile -t boat-tests .
docker run --rm boat-tests
```

## Setup

The download (775 MB) needs Python 3.11. Everything after it runs in a tools container, because that has PyTorch, and because Windows Smart App Control can block Python packages such as `pycocotools`.

```
pip install -r requirements.txt -r requirements-dev.txt
python -m scripts.fetch_modd2 --data data/modd2
docker build -t boat-tools -f training/export.Dockerfile training
docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.prepare_data --data data/modd2 --no-pictures
```

In Git Bash on Windows, first run `export MSYS_NO_PATHCONV=1`.

## The PyTorch models

The two `.pt` files are in the [model-2.0.0 release](https://github.com/JACOBISAAC04/boat-detector/releases/tag/model-2.0.0). Download them into `data/` (in Windows PowerShell 5, write `curl.exe`):

```
curl -L -o data/boat_modd2_coco_split_a_640.pt https://github.com/JACOBISAAC04/boat-detector/releases/download/model-2.0.0/boat_modd2_coco_split_a_640.pt
curl -L -o data/boat_modd2_coco_split_b_640.pt https://github.com/JACOBISAAC04/boat-detector/releases/download/model-2.0.0/boat_modd2_coco_split_b_640.pt
docker run --rm -v "${PWD}:/work" boat-tools sha256sum data/boat_modd2_coco_split_a_640.pt data/boat_modd2_coco_split_b_640.pt
```

The last command must print these SHA-256 checksums:

| File | SHA-256 |
|---|---|
| `boat_modd2_coco_split_a_640.pt` | `82389902e9dea9b500f6b4b0d1c207d5159705c2e8adebe380157cddabf9f3d2` |
| `boat_modd2_coco_split_b_640.pt` | `65397547b3db96d0deb5983d25b275ee1917a7941baca80b70cdf615cbc6fae9` |

## The four rows of the results table

In the table's order. Only the two middle ones need the `.pt` files.

```
docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.evaluate --data data/modd2 --split split_b --model models/yolo11n_coco.onnx --class-id 8 --name baseline_b --results data/check
docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.evaluate --data data/modd2 --split split_a --model data/boat_modd2_coco_split_a_640.pt --name model_a --results data/check
docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.evaluate --data data/modd2 --split split_b --model data/boat_modd2_coco_split_b_640.pt --name model_b --results data/check
docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.evaluate --data data/modd2 --split split_b --model models/boat_modd2_coco_split_b_640.onnx --name onnx_b --results data/check
```

## Speed

Run it for one model at a time, with nothing else running. Times differ from computer to computer.

```
docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.benchmark --data data/modd2 --model models/boat_modd2_coco_split_b_640.onnx --name onnx_b --runs 200 --results data/check/benchmark
```

## Tuning, failures and nearest frames

```
docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.tune --data data/modd2 --model models/boat_modd2_coco_split_b_640.onnx --results data/check
docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.find_failures --data data/modd2 --model models/boat_modd2_coco_split_b_640.onnx
docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.nearest_frames --data data/modd2 --results data/check
```

`tune` uses validation frames only. The last two also save pictures, in `data/failures` and `data/nearest`. `nearest_frames` takes a few minutes.

## Training notebooks, with their outputs

| Notebook | What it trained |
|---|---|
| [train_modd2_coco.ipynb](../training/train_modd2_coco.ipynb) | **The final A and B**, on Kaggle |
| [train_modd2_split_b.ipynb](../training/train_modd2_split_b.ipynb) | The first B without COCO photos, at 640 and 960 px, on Colab |
| [train_modd2_split_a.ipynb](../training/train_modd2_split_a.ipynb) | The first A without COCO photos, on Kaggle |

`train.ipynb`, `train_kaggle.ipynb` and `train_kaggle_coco.ipynb` are the same notebooks before they were run. They expect a `GH_TOKEN` secret, from when this repository was private, and a zip of the prepared MODD2 frames, made by `scripts/pack_data.py`.
