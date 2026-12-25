# shared/models

One folder per classifier. Each holds:

- `metrics.json`: the results file, filled by the model's owner (contract 2 in `../TEAM_HANDOFF.md`)
- `best.pt`: the weights, gitignored, same folder, same name for every model

| Folder | Owner |
|---|---|
| `custom_cnn/` | Shahd |
| `vgg16/` | Salma |
| `resnet50/` | Manar |
| `densenet121/` | MennaTullah |

The `metrics.json` in each folder is a template with every key already in it. Fill the values; do not add, rename or remove keys. `pytest` checks the shape.
