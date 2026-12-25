# Who downloads what

One rule: **Hafsa downloads both datasets, once. Everyone else works from what Hafsa publishes.**

Six people pulling the same images from Kaggle, in six different orders, against a dataset version Kaggle occasionally updates, is how two people end up training on slightly different data while believing they share a split.

## Hafsa only

**1. Garbage Classification** (Kaggle, `mostafaabla/garbage-classification`)

```bash
kaggle datasets download -d mostafaabla/garbage-classification -p data/raw --unzip
```

12 folders, mapped to the 7 classes by `FOLDER_TO_CLASS` in the current notebook:

| Source folder | Class |
|---|---|
| `cardboard` | cardboard |
| `paper` | paper |
| `plastic` | plastic |
| `metal` | metal |
| `trash` | trash |
| `biological` | organic |
| `brown-glass`, `green-glass`, `white-glass` | glass |

The dataset has 12 folders and 15,150 images. Three folders are not in `FOLDER_TO_CLASS` and are dropped: `clothes`, `shoes`, `batteries`. They are not one of the seven waste types the project sorts, so dropping them is a deliberate decision, not a bug. Record it in the report's dataset section, and give the counts after the drop, not the 15,150 headline.

**2. TACO** (Kaggle, `kneroma/tacotrashdataset`)

```bash
kaggle datasets download -d kneroma/tacotrashdataset -p data/raw --unzip
```

Photos plus `annotations.json`. Used twice: converted to YOLO format for Mai, and cropped into extra classifier images per the `TACO_TO_CLASS` map.

`kaggle` needs an API token at `~/.kaggle/kaggle.json` (Kaggle → Account → Create New API Token). That file is in `.gitignore`. Never commit it, never paste it in the group chat.

The notebook downloaded the same two datasets over plain HTTPS with `curl` against `https://www.kaggle.com/api/v1/datasets/download/{slug}`. Either route is fine; the Kaggle CLI is the one with retries built in.

## What Hafsa publishes

| Output | Where it goes | Committed to git? |
|---|---|---|
| `shared/data/splits/{train,val,test}.csv` | the repo | yes, this is contract 1 |
| `shared/data/classes.json` | the repo | yes |
| the prepared bundle `data/processed/{split}/{class}/*.jpg` | team Drive, one zip | no, too large |
| `data/yolo/{images,labels}/{train,val,test}` + `data.yaml` | team Drive, one zip | no, too large |
| the dataset summary table | the report | the numbers, yes |

Publish the bundle before anyone trains, and say in the group chat that it is final. If it changes after someone has trained, that person has to re-run.

## Everyone else

1. Download the prepared bundle from the team Drive, once, and unpack it at `data/processed/` in your own clone. Same zip for everyone means the same bytes.
2. Pull `shared/data/splits/*.csv` from git. They are small and they are the source of truth for which image is in which split.
3. Never re-download from Kaggle. Never re-split. If an image looks wrong, open an issue; Hafsa fixes the script and regenerates.

Mai also unpacks the YOLO zip at `data/yolo/`.

## Why not commit the data

The prepared bundle is several GB of JPEGs. Git stores every version of every byte, GitHub rejects files over 100 MB without LFS, and a clone would take longer than the training run. The manifests plus one published bundle give the same guarantee at none of the cost.

## If Hafsa's machine dies

The manifests in git still define the split exactly. Re-running `prepare_data.py` with the same seeds against the same two Kaggle datasets reproduces the same membership. That is the reason the seed and the stratification rule are written down in `TEAM_HANDOFF.md` rather than living in someone's memory.
