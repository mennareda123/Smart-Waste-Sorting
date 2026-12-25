# shared/data

| File | Who writes it | What it is |
|---|---|---|
| `classes.json` | Hafsa | the seven classes, in their frozen order |
| `splits/train.csv` | Hafsa | the training images, one per row |
| `splits/val.csv` | Hafsa | the validation images |
| `splits/test.csv` | Hafsa | the test images, measured once at the end |

Each split file has two columns, `filepath,label`, and a header even while it is empty. `filepath` is relative to the dataset root, for example `train/cardboard/kaggle_00001.jpg`.

These three files are the whole definition of "the same data" in this project. Hafsa produces them once, with `random_state=42` and a stratified 70/15/15 split. Everyone else reads them. Regenerating them with a different seed or a different rule invalidates every result in `shared/models/` and `shared/predictions/`.

The images themselves are not in git. Hafsa publishes the prepared bundle (`data/processed/{split}/{class}/*.jpg`) once through the team Drive folder; everyone unpacks it at `data/processed/` in their own clone. Unpacking the same bundle means the same bytes, which is what makes the split reproducible.

The full contract is in `../TEAM_HANDOFF.md`, section 1.
