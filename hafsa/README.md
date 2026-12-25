# hafsa - Data and interface

You own the data everything else is measured on, and the screen the project is shown through.

Two jobs that look unrelated and are not: the split decides whether the four-model comparison means anything, and the app is where the comparison becomes visible.

## What you produce

| Output | Path | Notes |
|---|---|---|
| data preparation script | `prepare_data.py` | download, clean, map, split, export |
| the frozen split | `shared/data/splits/{train,val,test}.csv` | contract 1, committed |
| the class list | `shared/data/classes.json` | committed, frozen order |
| the prepared bundle | `data/processed/{split}/{class}/*.jpg` | not committed, published as one zip |
| YOLO export for Mai | `data/yolo/{images,labels}/{train,val,test}` + `data.yaml` | not committed, published as one zip |
| the dataset summary | a table in the report | counts per class per split |
| the app | `app/streamlit_app.py` | upload and live camera |

## The contract you must follow

**You are the only person who writes contract 1** (`TEAM_HANDOFF.md`, section 1). Three CSVs, columns `filepath,label`, produced once.

- Cleaning before splitting: open each image to reject corrupt files, MD5 the bytes to drop duplicates.
- Split: 70/15/15, stratified by label, `random_state=42`. Keep the notebook's rule exactly.
- Write the manifests **after** the TACO crops land in the class folders, so they describe the final set, not the Kaggle-only set.
- `filepath` is relative to the dataset root, forward slashes: `train/cardboard/kaggle_00001.jpg`.
- Then announce in the group chat that the split is final. After that, regenerating it means five people re-train.

The rest of your work follows from that: if the split changes, everyone's numbers change.

## The app

`app/streamlit_app.py` must:

1. Read `shared/config.yaml` and take `active_model` from it. Resolve weights as `shared/models/{active_model}/best.pt` and classes from `shared/data/classes.json`. No model path in the code, no default that quietly ignores the config.
2. Accept an uploaded photo (`st.file_uploader`) and a live camera frame (`st.camera_input`).
3. Return the predicted class and its confidence, and show the image back.
4. Show the Grad-CAM overlay if Salma's module is available, and degrade quietly if it is not.
5. Handle the case where the chosen weights file does not exist yet: say which model is configured and that its weights are missing, instead of crashing.

The app should keep working when MennaTullah changes `active_model`, with no code edit.

## How to run

```bash
pip install -r hafsa/requirements.txt
python hafsa/prepare_data.py     # downloads, cleans, splits, exports
streamlit run hafsa/app/streamlit_app.py
```

Needs a Kaggle API token at `~/.kaggle/kaggle.json`. Never commit it.

## Definition of done

- The three manifests are committed, they match the prepared bundle exactly, and nobody needs to regenerate them.
- The bundle and the YOLO zip are on the Drive and Mai has confirmed the YOLO export opens.
- The app classifies an uploaded photo and a camera frame, and switches models by editing one line of `shared/config.yaml`.
- `pytest -q` passes from the repository root.
