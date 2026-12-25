# Smart Waste Sorting

A photo goes in. The classifier says what kind of waste it is, YOLOv8 finds more than one item in the same image, Grad-CAM shows what the classifier looked at, and a Streamlit app plus a dashboard present the result.

Four classifiers are trained and compared on one frozen split: a custom CNN with Residual and SE blocks, VGG16, ResNet50 and DenseNet121. A comparison is only worth something if every model saw exactly the same images, so the split and the result files are fixed by contract before anyone trains. Those contracts are in [TEAM_HANDOFF.md](TEAM_HANDOFF.md), and they are backed by real files in `shared/`, not by good intentions.

## Team

| Person | Folder | Part |
|---|---|---|
| Hafsa | `hafsa/` | Data preparation and the interface: both datasets, cleaning, the frozen split, TACO to YOLO format, Streamlit app (upload and live camera) |
| Shahd | `shahd/` | Custom CNN from scratch with Residual and SE blocks, hyperparameter tuning, the unified training notebook, final report |
| Salma | `salma/` | VGG16 transfer learning and tuning, Grad-CAM |
| Manar | `manar/` | ResNet50 transfer learning and tuning, augmentation strategies and the team's choice of augmentation |
| MennaTullah | `mennatullah/` | DenseNet121 transfer learning and tuning, the four-model comparison, best model selection, best model connected to YOLO |
| Mai | `mai/` | YOLOv8 trained on TACO to detect several items, dashboard of what was sorted |

Each folder is the person who owns it; the part they own is in the table above. GitHub handles and contact details go in [TEAM_ROSTER.md](TEAM_ROSTER.md).

## How the pieces connect

```text
Garbage Classification (12 folders)            TACO (photos + annotations.json)
                  \                                    /
                   Hafsa: clean, map 9 of 12 folders to 7 classes,
                   dedupe, stratified split, export TACO to YOLO format
                        |                            |
   shared/data/splits/{train,val,test}.csv      data/yolo/
                        |
                        +--> Shahd        custom CNN
                        +--> Salma        VGG16 + Grad-CAM
                        +--> Manar        ResNet50 + augmentation
                        +--> MennaTullah  DenseNet121
                        +--> Mai          YOLOv8 on TACO
                        |
      each model writes shared/models/{model}/metrics.json
                  and shared/predictions/{model}.csv
                        |
      MennaTullah: comparison, best model, shared/config.yaml
                        |
      Hafsa: Streamlit app        Mai: dashboard of what was sorted
```

## Classes

Seven, in this order, frozen in [`shared/data/classes.json`](shared/data/classes.json):

`cardboard`, `glass`, `metal`, `organic`, `paper`, `plastic`, `trash`

The order is alphabetical because that is the order `torchvision.datasets.ImageFolder` uses. Index `i` in any model's output is `classes[i]` for all four models. Do not reorder the list; every saved weight file and every row in `shared/predictions/` depends on it.

## Datasets

Two, and only Hafsa downloads them (see [docs/WHO_DOWNLOADS_WHAT.md](docs/WHO_DOWNLOADS_WHAT.md)):

- **Garbage Classification** (Kaggle, `mostafaabla/garbage-classification`): 12 folders, 15,150 images. The notebook maps nine folders to the 7 classes (`biological` to `organic`, the three glass folders to `glass`) and leaves `clothes`, `shoes` and `batteries` out, because they are not one of the seven waste types.
- **TACO** (Kaggle, `kneroma/tacotrashdataset`): photos with `annotations.json`, used for YOLO detection by Mai and for extra classifier crops.

Neither dataset is committed. The prepared image bundle is shared once through the team Drive folder, and everyone unpacks it at `data/processed/`.

## Quick start

```bash
git clone <repo-url>
cd Smart-Waste-Sorting
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-all.txt
pytest -q                        # checks that the shared contracts still hold
```

`requirements-all.txt` pulls in each person's `requirements.txt` with `-r`. If you only need your own part, install `pip install -r PersonN_.../requirements.txt`.

Then read your own folder README:

- [hafsa/README.md](hafsa/README.md)
- [shahd/README.md](shahd/README.md)
- [salma/README.md](salma/README.md)
- [manar/README.md](manar/README.md)
- [mennatullah/README.md](mennatullah/README.md)
- [mai/README.md](mai/README.md)

Training the four classifiers needs a CUDA GPU or a Colab/Kaggle GPU session. The data preparation, the comparison and the dashboard run on a laptop.

## Repository map

```text
Smart-Waste-Sorting/
├── hafsa/                            data prep, split, YOLO export, Streamlit app
├── shahd/                            custom CNN, unified training notebook, report
├── salma/                            VGG16, Grad-CAM
├── manar/                            ResNet50, augmentation study
├── mennatullah/                      DenseNet121, comparison, best model, YOLO hookup
├── mai/                              YOLOv8, detections, dashboard
├── shared/
│   ├── config.yaml                   the app's single model path
│   ├── data/
│   │   ├── classes.json              frozen class order
│   │   └── splits/                   train.csv val.csv test.csv   (contract 1)
│   ├── models/{custom_cnn,vgg16,resnet50,densenet121}/metrics.json  (contract 2)
│   ├── predictions/{model}.csv       one per model               (contract 3)
│   ├── detections/                   Mai's boxes           (contract 4)
│   └── tests/                        pytest checks on the contracts
├── docs/
│   ├── WHO_DOWNLOADS_WHAT.md         who gets the data, once
│   └── MIGRATION.md                  how the combined notebook is cut up
├── pytest.ini                        runs every folder's tests
├── requirements-all.txt
├── README.md  TEAM_HANDOFF.md  TEAM_ROSTER.md  SETUP.md
└── .gitignore
```

## Where the results live

- Per-model numbers: `shared/models/{model_name}/metrics.json`
- Per-model test predictions: `shared/predictions/{model_name}.csv`
- The comparison: built by MennaTullah from those two files only

No number goes into the report that is not in a `metrics.json`. If a table cell was typed by hand, it is wrong.

## Git rules

- `main` is protected. Nobody pushes to it directly.
- One branch per person, per task: `<name>-short-topic` (for example `salma-gradcam`).
- Every change reaches `main` through a Pull Request with at least one approval.
- Datasets, weights, `runs/` and checkpoints never enter git. `.gitignore` already blocks them.
- You do not edit another person's folder. Open an issue, or ask them.

Setup steps for the repository itself are in [SETUP.md](SETUP.md).
