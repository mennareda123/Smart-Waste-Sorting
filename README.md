# Smart Waste Sorting

A photo goes in. The classifier says what kind of waste it is, YOLO26n finds more than one item in the same image, Grad-CAM shows what the classifier looked at, and a Streamlit app plus a dashboard present the result.

Four classifiers are trained and compared on one frozen split: a custom CNN with Residual and SE blocks, VGG16, ResNet50 and DenseNet121. A comparison is only worth something if every model saw exactly the same images, so the split and the result files are fixed by contract before anyone trains. Those contracts are in [TEAM_HANDOFF.md](TEAM_HANDOFF.md), and they are backed by real files in `shared/`, not by good intentions.

## Team

| Person | Folder | Part |
|---|---|---|
| Hafsa | `hafsa/` | Data preparation and the interface: both datasets, cleaning, the frozen split, TACO to YOLO format, Streamlit app (upload and live camera) |
| Shahd | `shahd/` | Custom CNN from scratch with Residual and SE blocks, hyperparameter tuning, the unified training notebook, final report |
| Salma | `salma/` | VGG16 transfer learning and tuning, Grad-CAM |
| Manar | `manar/` | ResNet50 transfer learning and tuning, augmentation strategies and the team's choice of augmentation |
| MennaTullah | `mennatullah/` | DenseNet121 transfer learning and tuning, the four-model comparison, best model selection, best model connected to YOLO |
| Mai | `mai/` | YOLO26n trained on TACO to detect several items, dashboard of what was sorted |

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
                        +--> Mai          YOLO26n on TACO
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
├── mai/                              YOLO26n, detections, dashboard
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

# Setup

One person (whoever creates the repository) does this once, before anyone writes code. It takes about fifteen minutes.

The repository starts empty. Everything in this scaffold is dropped in at the first push.

## 1. Create the repository

1. Go to <https://github.com/new>.
2. Owner: your account. Name: `Smart-Waste-Sorting`. Description: "Waste classification and detection: custom CNN, VGG16, ResNet50, DenseNet121, YOLO26n."
3. Visibility: **Private** while the project is running. A public repository makes the datasets and the report public too, and the university may not want that.
4. Do **not** tick "Add a README file", `.gitignore` or a license. The scaffold already has a README and a `.gitignore`, and a pre-made one causes a merge on the first push.
5. Create repository.

## 2. Invite the other five

Settings → Collaborators → **Add people** → search by GitHub username or email → add each of the five → role **Write**.

Each person accepts the email invitation. Their access does not work until they accept.

If someone has no GitHub account, they create one first; the invite can be sent to the email they will sign up with.

## 3. Protect `main`

Settings → Branches → **Add branch protection rule** (older interface: "Add rule").

- Branch name pattern: `main`
- Tick **Require a pull request before merging**
  - Required approvals: `1`
- Tick **Do not allow bypassing the above settings** if it is offered, so the rule applies to you too.
- Leave "Require status checks" off. There is no CI yet, and an empty requirement blocks every PR.
- Save.

If GitHub refuses to enable this on a private repository without an upgrade, keep the repository private and use the team rule instead: nobody pushes to `main`, every change is a PR, and one other person approves. Say it once in the group chat so it is not a surprise at review time.

Result: nobody, including the owner, can push straight to `main`. Every change arrives as a Pull Request with one approval.

## 4. First push

From the folder that holds the scaffold, in a terminal:

```bash
git init
git add .
git commit -m "Project scaffold: folders, contracts, templates"
git branch -M main
git remote add origin https://github.com/<your-username>/Smart-Waste-Sorting.git
git push -u origin main
```

If git asks who you are:

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

The first push to an empty repository with no initial commit is accepted even with branch protection on, because the branch does not exist yet. If it is rejected, push once to a branch and open a PR from it:

```bash
git checkout -b scaffold
git push -u origin scaffold
```

then open the PR on GitHub and merge it yourself.

## 5. Branch naming

Every branch is `<name>-short-topic`, using the folder name from [TEAM_ROSTER.md](TEAM_ROSTER.md):

| Person | Folder | Example branch |
|---|---|---|
| Hafsa | `hafsa/` | `hafsa-splits` |
| Shahd | `shahd/` | `shahd-custom-cnn` |
| Salma | `salma/` | `salma-gradcam` |
| Manar | `manar/` | `manar-augmentation` |
| MennaTullah | `mennatullah/` | `mennatullah-comparison` |
| Mai | `mai/` | `mai-YOLO26n` |

Short topic, hyphens, no spaces, no uppercase. One branch per task; when a branch is merged, delete it and start the next one from a fresh `main`.

## 6. The daily loop

```bash
git checkout main
git pull
git checkout -b salma-gradcam
# work, commit
git add .
git commit -m "Add Grad-CAM overlay for VGG16"
git push -u origin salma-gradcam
```

Then open a Pull Request on GitHub, ask one person to review, and merge it yourself once approved.

If `main` has moved on since you branched:

```bash
git checkout main
git pull
git checkout salma-gradcam
git rebase main        # or: git merge main
```

## 7. First-run check for everyone

After cloning, each person runs:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements-all.txt
pytest -q
```

`pytest` should pass on the untouched scaffold. It fails when someone changes a shared file into a shape the contracts do not allow, which is exactly when you want to know.

# Team Roster

Six people, one per role. Add the GitHub handles before inviting anyone in `SETUP.md`, so the PR approvals land on the right accounts.

| Person | GitHub handle | Folder | Part |
|---|---|---|---|
| Hafsa | | `hafsa/` | Data and interface |
| Shahd | | `shahd/` | Custom CNN and report |
| Salma | | `salma/` | VGG16 and Grad-CAM |
| Manar | | `manar/` | ResNet50 and augmentation |
| MennaTullah | | `mennatullah/` | DenseNet121 and comparison |
| Mai | | `mai/` | YOLO26n and dashboard |

Each folder is the person who owns it; the part they own is in the table above.


Each folder is the person who owns it; the part they own is in the table above.

---

## Hafsa - Data and interface

**Part:** prepare the Garbage Classification and TACO datasets, clean them, produce the one frozen train/val/test split, convert TACO to YOLO format for Mai, and build the Streamlit app with photo upload and live camera.

**Produces:** `shared/data/splits/{train,val,test}.csv`, `shared/data/classes.json`, the prepared image bundle, `data/yolo/` plus `data.yaml`, and the app in `hafsa/app/`.

**Depends on:** MennaTullah for `active_model` in `shared/config.yaml`. Until the comparison is done, the app runs with whatever model is already trained.

**Done when:** the three manifests are committed and nobody needs to regenerate them; the bundle is on the Drive; the app takes an uploaded photo and a camera frame and returns a class and a confidence; `pytest` passes.

## Shahd - Custom CNN and report

**Part:** build the CNN from scratch with Residual and SE blocks, tune its hyperparameters, write the unified training notebook every model uses, and assemble the final report.

**Produces:** `shared/models/custom_cnn/metrics.json`, `shared/predictions/custom_cnn.csv`, the unified training notebook, and the report draft.

**Depends on:** Hafsa's split. Depends on Salma, Manar and MennaTullah for their sections of the report, and on MennaTullah's comparison table.

**Done when:** the custom CNN has a complete metrics file and predictions file on the frozen test split, the unified notebook runs end to end for a model name someone else supplies, and the report has every section with no number typed by hand.

## Salma - VGG16 and Grad-CAM

**Part:** VGG16 transfer learning with tuning, and Grad-CAM.

**Produces:** `shared/models/vgg16/metrics.json`, `shared/predictions/vgg16.csv`, the Grad-CAM module, and the Grad-CAM figures used in the report and, if Hafsa has time, in the app.

**Depends on:** Hafsa's split. Manar's augmentation choice, if the team adopts it before Salma trains.

**Done when:** the metrics and predictions files are complete, and Grad-CAM produces an overlay for a supplied image and a supplied model.

## Manar - ResNet50 and augmentation

**Part:** ResNet50 transfer learning with tuning, and a comparison of augmentation strategies with one choice the whole team uses.

**Produces:** `shared/models/resnet50/metrics.json`, `shared/predictions/resnet50.csv`, the augmentation study table, and the team's augmentation decision posted in the group.

**Depends on:** Hafsa's split. Everyone else depends on Manar's augmentation choice, so it should be decided early.

**Done when:** the metrics and predictions files are complete, and the augmentation comparison has numbers for each strategy on the same val split.

## MennaTullah - DenseNet121 and comparison

**Part:** DenseNet121 transfer learning with tuning, the comparison of all four models on the frozen test split, the choice of the best model, and connecting that model to YOLO's detections.

**Produces:** `shared/models/densenet121/metrics.json`, `shared/predictions/densenet121.csv`, the comparison table, `shared/config.yaml` with `active_model` set, and `shared/detections/*.classified.json`.

**Depends on:** all four metrics and predictions files. Cannot start the comparison before Shahd, Salma and Manar have delivered.

**Done when:** the comparison table is built by a script from the shared files only, the best model is set in the config, and each detection carries a predicted waste type.

## Mai - YOLO26n and dashboard

**Part:** train YOLO26n on TACO so one photo can yield several boxes, and build the dashboard of what was sorted.

**Produces:** `data/yolo/` consumer, `shared/detections/{image_id}.json`, the dashboard, and the detection statistics for the report.

**Depends on:** Hafsa's YOLO export and `data.yaml`. Depends on MennaTullah's classified detections for the dashboard's waste-type breakdown.

**Done when:** YOLO finds more than one object in a test image, the detection JSON matches the contract, and the dashboard shows counts by waste type from real files.

# mai - YOLO26n and dashboard

You own the part that finds things, and the part that counts them.

The classifier answers "what is this". You answer "there are three of them, here, here and here", and then "so what got sorted today".

## What you produce

| Output | Path | Notes |
|---|---|---|
| YOLO training script | `train_yolo.py` | trains on Hafsa's export |
| detections | `shared/detections/{image_id}.json` | contract 4 |
| detection statistics | `results/detections.csv`, a summary table | boxes per image, confidence distribution, per-class counts once MennaTullah classifies |
| the dashboard | `dashboard/` | Streamlit, reads the JSON files |
| weights | `runs/` or `weights/` | gitignored |
| a section for the report | `report_section.md` | mAP, precision/recall, what YOLO missed |

## Training YOLO26n

Hafsa gives you `data/yolo/` with `images/{train,val,test}`, `labels/{train,val,test}` and a `data.yaml`:

```yaml
path: .../data/yolo
train: images/train
val: images/val
test: images/test
nc: 1
names:
  0: waste
```

One class, `waste`, because what kind of waste it is comes from the classifier. The notebook exported it this way, and it is the right call: TACO's 60 categories map unevenly onto the 7 classes, and a detector trained on 60 thin categories is worse at finding objects than one trained on "waste".

- Start from `YOLO26nn.pt`, 50-100 epochs, `imgsz=640`. Adjust from there and record what you used.
- Report mAP50, mAP50-95, precision and recall on the val split, and the per-class-free confusion you would expect with one class: missed objects and false boxes.
- Do not touch `data/yolo/`'s split. It is Hafsa's, and it is the detection counterpart of the frozen classifier split.

## Detections

One JSON per image you run inference on, in the shape in `TEAM_HANDOFF.md` section 4 and `shared/detections/example.json`:

- `box` is `[x1, y1, x2, y2]` in pixels on the stored image, origin top-left.
- One entry per object. A photo with three bottles gets three entries; that is the whole point of this part.
- Record `conf_threshold`, so a reader knows why a faint box is absent.
- Run on the TACO test images at least, so MennaTullah can classify real detections.

## The dashboard

Streamlit, reading `shared/detections/*.json` and, when they exist, the `*.classified.json` files from MennaTullah:

- counts by waste type, as a bar chart
- number of objects per image, as a histogram
- a confidence distribution
- one image with its boxes drawn, and the predicted type on each box when the classified file exists
- a date or session filter only if you actually record sessions; a fake time axis is worse than none

Keep it read-only. The dashboard reads files; it does not train, download or write into `shared/`.

## The contract you must follow

Contract 4 in `TEAM_HANDOFF.md`. Your files are `{image_id}.json`. MennaTullah writes `{image_id}.classified.json`. Never edit a classified file, and never let a script of yours overwrite one.

The dashboard must keep working when the classified files are missing: show the boxes, skip the labels, and say the classification is not available yet.

## Definition of done

- YOLO finds more than one object in at least some test images, and the figure in your report section proves it.
- `shared/detections/*.json` files validate against the contract shape (`pytest` checks the example).
- The dashboard shows real counts from real files, with and without MennaTullah's classified files present.

{
  "image_id": "example",
  "image_path": "test/images/taco_00042.jpg",
  "width": 1280,
  "height": 960,
  "model": "YOLO26nn",
  "conf_threshold": 0.25,
  "detections": [
    {"class_id": 0, "class_name": "waste", "score": 0.91, "box": [120.5, 88.0, 402.0, 355.5]},
    {"class_id": 0, "class_name": "waste", "score": 0.63, "box": [700.0, 410.0, 915.5, 640.0]}
  ]
}

