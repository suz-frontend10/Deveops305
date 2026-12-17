> Latest visual update: custom SVG envelope artwork, check-seal sticker, outlined chat illustration, dot textures, offset shadows, and press/hover effects. The existing lime/black/white palette is retained. Decorations are hidden from screen readers and reduced-motion preferences are respected. All artwork is embedded in app.py; only app.py and styles.css need replacing.

# Message Atelier — SMS spam detector

A modular Jupyter project with a spacious lime-green, black and white Streamlit interface, retrained on the supplied two-column dataset. The executed notebook and trained artifacts are included: you can launch the UI without retraining.

## Project Features

- **Single-message and CLI inference (`predict.py`, `preprocessing.py`)**: Normalizes text with Unicode NFKC, replaces URLs (`urltoken`) and currency symbols (`moneytoken`), applies Porter stemming, and classifies messages via a TF-IDF vectorizer and calibrated class-weighted SVM (`SPAM`, `NOT SPAM`, or `UNABLE TO CLASSIFY` when no known vocabulary matches) with confidence estimates.
- **Batch CSV inspection and safe export (`batch.py`)**: Validates UTF-8 CSV uploads (up to 5 MB, 1–5,000 rows, and 10,000 characters per message) and sanitizes spreadsheet formula prefixes on CSV export.
- **Streamlit web interface (`app.py`, `styles.css`)**: Offers two focused workflows—*Check a message* (with recent check history) and *Batch inspection*—running offline with pre-trained artifacts.
- **Reproducible training and verification (`spam.ipynb`, `run_notebook.py`, `test_project.py`)**: Includes the executed training notebook, evaluation outputs in `reports/`, and six end-to-end integration tests.

## Quick start (Windows PowerShell)

Install Python **3.12**. Extract the ZIP, open a terminal inside `spam_detection_system`, then run:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address printed by Streamlit, normally http://localhost:8501. Leave the terminal open. Press Ctrl+C to stop. No API key, database, or NLTK corpus download is required. Internet is needed for the initial package installation, not for inference.

## Quick start (macOS / Linux)

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

## View or retrain the notebook

From the same project folder on Windows:

```powershell
.venv\Scripts\python.exe -m notebook spam.ipynb
```

Select the Python kernel and use **Restart Kernel and Run All Cells**. Alternatively execute and save every cell automatically:

```powershell
.venv\Scripts\python.exe run_notebook.py
```

On macOS/Linux substitute `.venv/bin/python` for `.venv\Scripts\python.exe`. For a host that prohibits Jupyter kernel sockets, use `run_notebook.py --in-process`; this executes the same notebook cells sequentially through IPython and records their outputs.

Retraining overwrites `artifacts/` and generated reports. Restart Streamlit after retraining because it caches the loaded model. Do not run `legacy/original_app.py`: it is retained for reference only.

## Command-line prediction and tests

```powershell
.venv\Scripts\python.exe predict.py "Can we meet for lunch tomorrow?"
.venv\Scripts\python.exe -m unittest -v test_project.py
```

## Contents

```text
spam.ipynb                  Executed notebook: 23 code cells, 25 markdown cells
app.py                      Separate Streamlit UI
styles.css                  All custom styling and Pantone color variables
preprocessing.py            Shared Unicode cleaning and stemming
predict.py                  Shared inference and CLI
batch.py                    CSV validation and spreadsheet-safe export
run_notebook.py              Standard / in-process notebook execution
requirements.txt            Tested core dependency versions
.streamlit/config.toml      Light theme, upload limit, telemetry setting
data/messages.csv           New dataset, byte-for-byte unchanged
artifacts/model.pkl         Calibrated class-weighted SVM
artifacts/vectorizer.pkl    Training-fitted TF-IDF vectorizer
artifacts/metrics.json      Metrics, split sizes, dataset hash and versions
reports/                    Audit, predictions, matrix, comparison, tests
PROJECT_REPORT.md           Exploration, changes, design, results and limits
test_project.py             Six end-to-end / integration test cases
legacy/                     Original notebook, app, CSV and reference images
```

The original repository history and obsolete model files are excluded from the updated package. The original notebook, app and data are preserved under `legacy` for comparison; the application only loads the new artifacts.

## Results

On **1,025 held-out messages**: accuracy **98.44%**, spam precision **97.39%**, spam recall **89.60%**, spam F1 **93.33%**.

| Actual / predicted | NOT SPAM | SPAM |
|---|---:|---:|
| NOT SPAM | 897 | 3 |
| SPAM | 13 | 112 |

The replacement data overlaps heavily with the old collection. These results do not establish generalization to current scams, email, or other languages. Confidence is an estimate, not a guarantee of safety.

## UI and palette

The interface follows the supplied bold graphic reference: oversized sans-serif headings, lime green (#79FA3B), black (#111111), warm off-white (#F6F6F0), sharp borders and generous spacing. A pale peach (#FFE5D9) distinguishes spam results. Edit the CSS variables at the top of styles.css to change colors.

Desktop places message input and assessment in separate columns. On narrow screens they stack vertically. Recent checks sit beneath the main workspace. The only two tabs are Check a message and Batch inspection. Model Notes, evaluation metrics, model names and implementation explanations are removed from the application. The notebook and technical reports remain available to the developer.

Batch results persist across ordinary reruns and are cleared when the uploaded file or selected column changes. The visible table presents row, message, result and confidence. CSV downloads retain the full result fields.

### Upgrade an existing installation

Stop Streamlit with Ctrl+C. Copy the new `app.py` and `styles.css` over the files in your existing project folder. Keep your existing `.venv` folder. Restart:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

No dependency installation or model retraining is needed for this UI update. The full archive also includes updated tests and documentation.

## Validation boundary

The notebook was executed completely, saved-artifact predictions were verified against every test prediction, and all six integration tests passed, including Streamlit AppTest interaction flows and batch helpers. This environment prohibited server sockets and had no browser renderer, so live browser screenshots and mobile browser rendering were not verified here. The actual CSV uploader widget was not browser-tested; its parsing, limits, inference and export helpers were tested directly.

### UI abstention and metric coverage

The classifier metrics include all 1,025 held-out messages. Two ham texts (`hanks lotsly!` and `Erutupalam thandiyachu`) have no learned vocabulary; the underlying model predicts ham but the UI returns UNABLE TO CLASSIFY. UI verdict coverage is **1,023 / 1,025 = 99.80%**. On classified messages the matrix is `[[895,3],[13,112]]`; spam precision, recall and F1 are unchanged. Saved raw probabilities are verified across all 1,025 messages; shared UI inference is additionally checked on the 1,023 supported messages.
