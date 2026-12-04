# Predicting whether a Codeforces contestant solves a problem after a rejected submission

Machine Learning and Data Analytics, CW1. Student ID: 00018441.

During a live Codeforces round a contestant submits a solution and it is rejected. This project predicts, from what is
known at that moment, whether the contestant will get the same problem accepted before the round ends. It is a binary
classification problem with one row per rejected submission.

- **Live app:** https://cf-recovery.streamlit.app
- **Notebook:** [`notebooks/cf_recovery.ipynb`](notebooks/cf_recovery.ipynb) (with outputs)

## Repository layout

```
├── notebooks/
│   ├── cf_recovery.ipynb     the full analysis with outputs
│   └── cf_recovery.py        the same notebook in jupytext format
├── streamlit_app.py          entry point of the Streamlit app
├── app/                      one file per app page
├── src/fetch_data.py         downloads the raw dataset from the Codeforces API
├── data/
│   ├── raw/                  the dataset: four tables and a manifest with checksums
│   └── processed/            tables written by the notebook and read by the app
├── models/                   the fitted final model written by the notebook
├── pyproject.toml, uv.lock   dependencies and their exact locked versions
├── requirements.txt          the same locked versions, but for pip
└── LICENSE                   MIT
```

## Setup

Python 3.13 or newer is required. From a terminal, with `pip`:

```bash
git clone https://github.com/00018441/cf-recovery.git
cd cf-recovery
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Running

Prerequisite: an activated environment.

| Command                                   | Description                               |
| ----------------------------------------- | ----------------------------------------- |
| `streamlit run streamlit_app.py`          | Starts the app at http://localhost:8501   |
| `jupyter lab notebooks/cf_recovery.ipynb` | Opens the notebook with its saved outputs |

To run the notebook, choose Run > Run All Cells in JupyterLab; a full run takes about 4 minutes on 8 CPU cores. The
notebook reads `data/raw/` and writes to `data/processed/` and `models/`. The app reads the files the notebook wrote
(already committed), so it works without running the notebook first.

### uv

With uv installed, `uv sync` builds the same environment from the lock file (and installs Python 3.15 if missing). Each
command above then runs with `uv run` in front, for example `uv run streamlit run streamlit_app.py`.

## Data

The tables in `data/raw/` are described in detail in the notebook. Downloading them again takes about 30 minutes:

```bash
python src/fetch_data.py
```

A new download can differ from the snapshot, because Codeforces can re-judge or remove submissions later.

**Privacy.** Codeforces handles are replaced by integer `user_id` values and the mapping is not published for privacy
reasons.

## Licence

The source code is released under the [MIT licence](LICENSE). The data in `data/` comes from the public Codeforces API
and is not covered by it.
