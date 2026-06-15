# LEGO Part Identifier

Identify a LEGO part from a photo using a trained PyTorch model, shown through a
simple Flask web app. Upload a picture of a brick and the model returns its most
likely part numbers.

The repository already includes the **trained model** and a **small sample of the
dataset**, so you can run the web app immediately — no training or downloading of
the full dataset required.

---

## Quick start — run the web app (Windows)

Open **PowerShell** in the project folder and run:

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install the required packages
#    (this downloads PyTorch, ~2 GB — do it on a good connection)
pip install -r requirements.txt

# 3. Start the web app
python -m webapp.app
```

Then open your browser at **http://127.0.0.1:5000/** (the app also tries to open it
automatically). Upload a photo of a LEGO brick and see the prediction.

To stop the server, press `Ctrl + C` in PowerShell.

> **Requirements:** Python 3.10+ installed and on your PATH (`python --version`).

---

## What's in this repository

| Folder / file | Description |
|---------------|-------------|
| `webapp/`     | Flask web app (`app.py`) and the prediction code (`predict.py`) |
| `webapp/_uploads/` | Sample brick photos you can use to test the app |
| `models/`     | Trained models — `best_part_only.pt` is used by the web app |
| `src/`        | Model definition, training and data-loading code |
| `scripts/`    | Helper scripts to build the dataset index and train |
| `data/legoPartsDataset/` | Small image sample (100 per part) for the dataset / training demo |
| `data/real_index.csv` | Index of the sample images used for train/validation |
| `requirements.txt` | All Python packages needed to run the project |

---

## Optional — run the training / validation

The model is already trained, but you can reproduce the train/validation split on the
included sample:

```powershell
python -m src.train_part_only
```

This reads `data/real_index.csv` and splits it into training and validation sets
(see `src/utils.py`). With only the small sample included here it is for demonstration;
the full result was trained on a much larger dataset.

---

## Optional — rebuild the full dataset

Only needed if you want to download the complete image set again from Rebrickable.
This requires a free Rebrickable API key and is **not** needed to run the web app.

```powershell
$env:REBRICKABLE_API_KEY="<your-rebrickable-api-key>"
python scripts/prepare_common_parts.py --csv data/raw/inventory_parts.csv --top 150
python scripts/download_images.py --parts data/datasets/common_parts.txt
python scripts/train_part_only.py
```
