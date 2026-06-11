# colab_practice

Research codebase for the **EchoNext** dataset, set up for a GitHub ↔ Colab ↔ Google Drive workflow.

## Sources of truth

| What | Where |
|---|---|
| Code | GitHub (`saadsyedworks/colab_practice`) |
| Data | Google Drive (`MyDrive/EchoNext - 1.1.1`) |
| Outputs (metrics, figures, predictions) | Google Drive (`MyDrive/Colab Practice`) |
| Compute | Google Colab — **temporary**, nothing is trusted to persist there |

Data, checkpoints, and large outputs are **never** committed to git (see `.gitignore`).

## Layout

```
configs/      YAML configs (paths, hyperparameters)
scripts/      Reproducible command-line entry points (the real logic lives here)
notebooks/    Thin Colab orchestration layers that call the scripts
outputs/      Generated artifacts (git-ignored; copied to Drive)
```

## Quick start (Colab)

Open `notebooks/01_inspect_data.ipynb` in Colab and run it top to bottom. It will:

1. Mount Google Drive
2. Clone this repo into `/content/colab_practice`
3. Install `requirements.txt`
4. Run the analysis script against the Drive-mounted dataset
5. Copy the resulting report back to your Drive outputs folder

## Scripts

### `scripts/inspect_data.py`

Walks a dataset directory and writes a `data_report.{json,md}` inventory:
file counts and sizes by type, plus per-format previews (CSV/Parquet columns &
dtypes, JSON structure, NumPy shapes, image dimensions, WFDB headers).

```bash
python scripts/inspect_data.py \
    --data-dir "/content/drive/MyDrive/EchoNext - 1.1.1" \
    --output-dir outputs
```
