# Ogma sym-only clean-slate reproduction

This branch replaces the Ogma result JSONs with clean-slate reruns using the `sym-only` routing configuration.

## Summary

The clean rerun used `task=SYM` for every MTEB task. No task used QRY routing.

Leaderboard aggregate means: collapse CQADupstack to one task, compute the mean within each MTEB task type, then average the task-type means.

| model | PR #525 leaderboard aggregate | clean sym-only leaderboard aggregate | delta |
|---|---:|---:|---:|
| `axiotic/ogma-micro` | 52.1801 | 51.5429 | -0.6372 |
| `axiotic/ogma-mini` | 53.0644 | 52.9235 | -0.1409 |
| `axiotic/ogma-small` | 56.3180 | 55.7571 | -0.5609 |
| `axiotic/ogma-base` | 57.0191 | 56.5394 | -0.4797 |

Micro config comparison from the clean rerun:

| config | leaderboard aggregate |
|---|---:|
| `micro-sym-only` | 51.5429 |
| `micro-sym-qry` | 51.3715 |

`sym-only` is ahead of `sym-qry` for micro by +0.1714 points.

## How the clean rerun calls Ogma

The rerun mirrors `mteb run` but patches Ogma's task-token routing before model construction.

```python
import mteb
from mteb.cache import ResultCache
from mteb.models.model_implementations import axiotic_models

# Force symmetric task token for every task.
axiotic_models.OgmaWrapper._resolve_task_token = staticmethod(lambda task_metadata: "SYM")

model = mteb.get_model("axiotic/ogma-micro", None, device="cuda:0")
tasks = mteb.get_tasks(tasks=["ArguAna", "MSMARCO", "STSBenchmark"])

mteb.evaluate(
    model,
    tasks,
    cache=ResultCache("results/micro-sym-only"),
    encode_kwargs={},
    overwrite_strategy="only-missing",
)
```

Equivalent command used by the local runner:

```bash
./condaenv/bin/python scripts/run_mteb_bench.py \
  --model axiotic/ogma-micro \
  --config sym-only \
  --tasks-file scripts/mteb_en_v1_54.txt \
  --output-folder results/micro-sym-only \
  --device cuda:0
```

The runner applies two local patches before `mteb.get_model(...)`:

1. `OgmaWrapper._resolve_task_token(...) -> "SYM"` for all tasks.
2. RoPE cache device fix so CUDA cache tensors are built on the same device as `inv_freq`.

No QRY route was used in these sym-only JSONs.

## Leaderboard aggregate script

Use this script for all Ogma leaderboard aggregate calculations:

```bash
cd /mnt/nvme-fast0/scratch/heph-mteb-rerun/results-repo
../condaenv/bin/python scripts/leaderboard_aggregate.py <result-dir> --reference-dir <reference-result-dir>
```

Definition:

1. Select one leaderboard score per task.
2. Collapse CQADupstack subset files into a single `CQADupstackRetrieval` score.
3. Compute the mean within each MTEB task type.
4. Compute the mean of those task-type means.

## Environment

```text
Python 3.12.13
mteb==2.13.1
torch==2.10.0+cu128
transformers==5.8.0
sentence-transformers==5.5.0
datasets==4.8.5
numpy==2.4.4
scipy==1.17.1
scikit-learn==1.8.0
huggingface-hub==1.14.0
```

GPU host: Forge

```text
GPU0: NVIDIA GeForce RTX 4090, driver 575.57.08, 24564 MiB
GPU1: NVIDIA GeForce RTX 4090, driver 575.57.08, 24564 MiB
GPU2: NVIDIA GeForce RTX 5090, driver 575.57.08, 32607 MiB
```

Runner hashes from the clean rerun workspace:

```text
scripts/run_mteb_bench.py        eafb3635f532a6c6e9e57d3fb255093702d23ed40c36eca73b4de95e6a564410
scripts/leaderboard_aggregate.py 0416daefa84643b306988aea79811159b7688dffc79ddb42f02093d79fd4f2f3
```

## Result source directories

```text
/mnt/nvme-fast0/scratch/heph-mteb-rerun/results/micro-sym-only
/mnt/nvme-fast0/scratch/heph-mteb-rerun/results/mini-sym-only
/mnt/nvme-fast0/scratch/heph-mteb-rerun/results/small-sym-only
/mnt/nvme-fast0/scratch/heph-mteb-rerun/results/base-sym-only
```
