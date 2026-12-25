# shared

Everything that crosses from one person to another lives here, and only here.

| Path | Contract | Writer | Reader |
|---|---|---|---|
| `data/classes.json` | frozen class order | Hafsa | everyone |
| `data/splits/{train,val,test}.csv` | 1: the frozen split | Hafsa | Shahd, Salma, Manar and MennaTullah |
| `models/{model}/metrics.json` | 2: the results file | Shahd, Salma, Manar and MennaTullah | MennaTullah |
| `predictions/{model}.csv` | 3: test predictions | Shahd, Salma, Manar and MennaTullah | MennaTullah |
| `detections/{image_id}.json` | 4: detections | Mai | MennaTullah |
| `detections/{image_id}.classified.json` | 4: detections with a waste type | MennaTullah | Hafsa, Mai |
| `config.yaml` | 5: the app's single model path | MennaTullah | Hafsa |
| `tests/` | checks that the above still hold | whoever breaks one | `pytest` |

Read `../TEAM_HANDOFF.md` before writing anything here. A change to a file in this folder reaches five other people's results.
