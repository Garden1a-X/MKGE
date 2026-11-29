# Released data

## Constructed knowledge graphs

The six constructed item/user knowledge graphs are hosted on [Hugging Face Datasets](https://huggingface.co/datasets/AoXu777/MKGE), including the updated Beauty item graph. Download them from the MKGE repository root to retain the paths expected by the existing training configurations:

```bash
pip install huggingface_hub
```

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="AoXu777/MKGE",
    repo_type="dataset",
    allow_patterns="data/**",
    local_dir=".",
)
```

The dataset page also provides six Parquet subsets for browsing and loading with the `datasets` library:

```python
from datasets import load_dataset

graph = load_dataset("AoXu777/MKGE", "ml-1m-item-kg", split="train")
```

Available configurations: `ml-1m-item-kg`, `ml-1m-user-kg`, `amazon-beauty-item-kg`, `amazon-beauty-user-kg`, `amazon-videogames-item-kg`, and `amazon-videogames-user-kg`.

The Hub split name `train` denotes the complete released graph file; it does not define a new interaction split.

## Interaction files

The Hugging Face release contains the constructed graphs. The three `.inter` files are still required for training, with user and item IDs matching those graphs. If you already downloaded the released interactions, keep those files in place. The existing [review-release archive](https://anonymous.4open.science/api/repo/MKGE-3556/zip) remains the interaction-file download source:

```bash
curl -fL https://anonymous.4open.science/api/repo/MKGE-3556/zip -o /tmp/MKGE-review-release.zip
unzip /tmp/MKGE-review-release.zip \
  data/ml-1m/ml-1m.inter \
  data/amazon-beauty/amazon-beauty.inter \
  data/amazon-videogames/amazon-videogames.inter -d .
```

Expected paths:

| Dataset | Interaction file | Item graph | User graph |
| --- | --- | --- | --- |
| MovieLens 1M | `data/ml-1m/ml-1m.inter` | `data/ml-1m/ml-1m.item.kg` | `data/ml-1m/ml-1m.user.kg` |
| Amazon Beauty | `data/amazon-beauty/amazon-beauty.inter` | `data/amazon-beauty/amazon-beauty.item.kg` | `data/amazon-beauty/amazon-beauty.user.kg` |
| Amazon Video Games | `data/amazon-videogames/amazon-videogames.inter` | `data/amazon-videogames/amazon-videogames.item.kg` | `data/amazon-videogames/amazon-videogames.user.kg` |

Then follow the dataset-specific training commands in the root README.
