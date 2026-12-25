# Reproduce the numbers

Run everything from the repo folder. The splits and results are already in the repo, so these commands write to `data/`, which git ignores.

## Tests

```
docker build --target test -f service/Dockerfile -t boat-tests .
docker run --rm boat-tests
```

## Setup

First run the first four commands in the README: they download MODD2, build the tools container and prepare the data. In Git Bash on Windows, also run `export MSYS_NO_PATHCONV=1`.

Everything below runs in that container, because it has PyTorch, and because Windows Smart App Control can block Python packages such as `pycocotools`.

## The other rows of the table

The two `.pt` files are not in the repo. `training/train_modd2_coco.ipynb` makes them. Put them in `data/`.

```
docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.evaluate --data data/modd2 --split split_b --model models/yolo11n_coco.onnx --class-id 8 --name baseline_b --results data/check
docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.evaluate --data data/modd2 --split split_a --model data/boat_modd2_coco_split_a_640.pt --name model_a --results data/check
docker run --rm -v "${PWD}:/work" boat-tools python -m scripts.evaluate --data data/modd2 --split split_b --model data/boat_modd2_coco_split_b_640.pt --name model_b --results data/check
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

`train.ipynb`, `train_kaggle.ipynb` and `train_kaggle_coco.ipynb` are the same notebooks before they were run.
