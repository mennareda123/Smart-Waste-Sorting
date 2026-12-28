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
