# shared/predictions

One file per classifier, written by that model's owner: `custom_cnn.csv`, `vgg16.csv`, `resnet50.csv`, `densenet121.csv`.

Columns, in this order:

```text
filepath,predicted,true,confidence
```

One row per image in `shared/data/splits/test.csv`, with the identical `filepath` string, class names rather than indices, and the softmax probability of the predicted class in `confidence`.

MennaTullah's comparison reads these files and the `metrics.json` files, and nothing else. See contract 3 in `../TEAM_HANDOFF.md`.
