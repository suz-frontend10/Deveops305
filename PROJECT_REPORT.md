> Latest visual update: custom SVG envelope artwork, check-seal sticker, outlined chat illustration, dot textures, offset shadows, and press/hover effects. The existing lime/black/white palette is retained. Decorations are hidden from screen readers and reduced-motion preferences are respected. All artwork is embedded in app.py; only app.py and styles.css need replacing.

# UI update — 24 October 2026

The user supplied a new bold lime-green/black graphic reference. That direction supersedes the original neo-classical palette and styling described in the historical report below.

Current changes: remove Model Notes and all model/training/evaluation copy from the interface; retain two navigation tabs; use a spacious desktop input/result split, stacked mobile layout, large sans-serif typography, sharp borders and a separate history section. Batch results now persist in session state until the upload/column changes. Main palette: #79FA3B, #111111, #F6F6F0 and #FFFFFF; spam result uses #FFE5D9. Prediction artifacts and notebook are unchanged. Six tests pass, including a two-tab/technical-copy regression check. Browser rendering remains unverified in this socket-restricted environment.

For an existing installation, replace app.py and styles.css and restart Streamlit. No retraining or dependency changes are required.

---

## Original implementation report (historical UI description)

# Exploration, implementation and evaluation

## 1. Original project inspected before changes

The ZIP contained `spam.ipynb`, `app.py`, `spam.csv`, `model.pkl`, `vectorizer.pkl`, ten PNG code screenshots (`nlp1`–`nlp9`, `mlp10`), and Git metadata. The 19-cell notebook and complete application source were read. The images show code snippets corresponding to the notebook. The old pickled artifacts were not used to train or serve the new application; the notebook's stored outputs provide the historical comparison.

| Original cell | Purpose |
|---:|---|
| 0 | Imports pandas, NumPy, NLTK, classifiers, TF-IDF and metrics |
| 1 | Downloads stop words, loads Latin-1 CSV, selects v1/v2 |
| 2 | Maps ham/spam to 0/1 |
| 3 | Drops duplicate rows |
| 4 | Lowercases and removes nonalphabetic characters |
| 5 | Removes NLTK English stop words |
| 6 | Porter stemming |
| 7 | Stratified 80/20 split; fit/transform TF-IDF |
| 8 | Checks label shapes |
| 9–10 | Trains and evaluates logistic regression |
| 11 | Trains and evaluates linear SVM |
| 12–13 | Trains and evaluates Multinomial Naive Bayes |
| 14 | SVM classification report, with reversed arguments |
| 15 | Example message prediction |
| 16 | Repeats classification report, also reversed |
| 17 | Confusion matrix, with reversed arguments |
| 18 | Saves SVM and vectorizer |

The old UI loads two pickles from the working directory, duplicates preprocessing, depends on a downloaded NLTK stop-word corpus, and shows a basic binary result. It has no confidence, examples, history, batch checking, or model dashboard.

## 2. New dataset audit

| Check | Finding |
|---|---|
| File | Supplied `SPAM text message 20170820 - Data.csv`, retained as `data/messages.csv` |
| Encoding and columns | UTF-8; `Category`, `Message` |
| Rows | 5,572 |
| Labels | ham: 4,825 (86.59%); spam: 747 (13.41%) |
| Imbalance | About 6.46 ham messages per spam message |
| Missing / blank messages | 0 / 0 |
| Exact duplicate rows | 415 |
| Normalized duplicate messages | 416 (Unicode NFKC, casefold, whitespace normalization) |
| Conflicting labels for normalized text | 0 |
| Non-ASCII messages | 480; Unicode is not treated as corruption |
| Unicode replacement characters | 0 |
| Message length | 2–910 characters; median 61, mean 80.37 |
| Empty after cleaning | 2 ham messages containing only smiley emoticons |
| Further preprocessing-equivalent duplicates | 29 |
| Final modeling dataset | 5,125: 4,498 ham and 627 spam |

Text includes informal SMS spelling, abbreviations, URLs, phone numbers, currency signs and emoticons. The original alphabet-only cleaning discarded several useful spam signals. The updated cleaning keeps digits, substitutes URL and money tokens, normalizes Unicode, and retains common words and negations before stemming. Unsupported or vocabulary-empty UI input produces an explicit abstention instead of confident ham.

The old CSV also has 5,572 rows with the same class totals, but has five columns, including three mostly empty extra columns. The new and old text columns share **4,604 exactly matching unique messages after trimming whitespace**. The replacement therefore appears to be another export of substantially the same collection; no claim is made that it is newer, independent, or categorically better. The date in its filename is not verified provenance. Near-duplicate campaign templates may remain even after exact/preprocessed deduplication.

## 3. Pipeline changes and evaluation protocol

The new notebook has **23 executable cells and 25 markdown cells**, retaining the original stage order and three model families. New audit, class-weight, calibration and reload checks have their own sections. Every code cell was executed and outputs saved.

- Load the new UTF-8 schema; map Category→label, Message→message, ham→0, spam→1. Reject unknown labels and conflicting duplicate labels.
- Remove normalized duplicates, empty processed strings and identical processed texts before splitting. Assert all three splits are disjoint for both normalized and processed inputs.
- Use seed 42 and stratification: **3,075 train / 1,025 calibration / 1,025 test** (60/20/20).
- Fit unigram/bigram TF-IDF with sublinear term frequency only on training data. Never fit vocabulary/IDF on calibration or test text.
- Use `class_weight='balanced'` for logistic regression and LinearSVC, calculated from training labels. This increases the importance of scarce spam examples without generating artificial text or duplicating examples. Naive Bayes remains the unweighted baseline from the original comparison structure.
- Keep SVM as the deployment choice in advance. Fit it on training data; freeze it and fit sigmoid probability calibration on the natural-prevalence calibration split. The decision threshold is fixed at 0.5.
- Evaluate once per final model on the untouched test set. Actual labels precede predicted labels in all metric calls. Comparisons do not choose models or tune the threshold.
- Save the evaluated model and TF-IDF; do not refit on test data. Reload and compare probabilities against every saved test prediction.

`preprocessing.py` is shared by notebook and UI. `predict.py` loads only the new `artifacts/model.pkl` and `artifacts/vectorizer.pkl`. Model files use joblib and should only be loaded from trusted sources. Dependency versions and the input SHA-256 are recorded for reproducibility.

## 4. Model performance

Precision, recall and F1 below are for the positive **spam** class.

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Balanced logistic regression | 97.76% | 90.48% | 91.20% | 90.84% |
| Balanced linear SVM, uncalibrated | 98.34% | 96.55% | 89.60% | 92.95% |
| Multinomial Naive Bayes | 92.29% | 100.00% | 36.80% | 53.80% |
| **Deployed calibrated SVM** | **98.44%** | **97.39%** | **89.60%** | **93.33%** |

Naive Bayes' high precision comes with many missed spam messages. This illustrates why accuracy or precision alone is insufficient.

Deployed confusion matrix, **rows actual / columns predicted**:

| | NOT SPAM | SPAM |
|---|---:|---:|
| NOT SPAM | 897 | 3 |
| SPAM | 13 | 112 |

Test support: 900 ham, 125 spam. There are 3 false alarms and 13 missed spam messages. Brier score: **0.01399** (lower is better). Probabilities are calibrated estimates for this distribution, not guaranteed correctness or sender verification. No statistical significance claim is made from this single split.

### Historical comparison

The original notebook stored `confusion_matrix(predicted, actual) = [[900,18],[3,113]]`. Transposing it to actual/predicted orientation gives `[[900,3],[18,113]]`:

| Model / data | Test size | Accuracy | Spam precision | Spam recall | Spam F1 |
|---|---:|---:|---:|---:|---:|
| Original SVM, corrected stored results | 1,034 | 97.97% | 97.41% | 86.26% | 91.50% |
| Updated calibrated SVM | 1,025 | 98.44% | 97.39% | 89.60% | 93.33% |

The historical results are recovered from stored outputs, **not a fresh run of the old pipeline**. Different preprocessing, deduplication, data ordering and splits prevent causal or apples-to-apples attribution to the replacement dataset. A controlled experiment on a shared external holdout would be needed for that claim.

## 5. Neo-classical UI

**The Message Atelier** uses a centered, symmetrical layout, a thin SVG triangular pediment, cornice-like double rules, double column edges, an engraved verdict plaque, Roman-numeral navigation and a restrained leaf divider. CSS creates a subtle marble-like texture; there are no external image assets or font requests. Georgia provides elegant serif headings; Arial keeps body and input text readable.

| Requested color | Chosen approximate HEX | RGB | Role |
|---|---|---|---|
| Pantone P 3-9 C | #F2F0E8 | 242, 240, 232 | Parchment / marble background and light button text |
| Pantone P 104-8 C | #0051A0 | 0, 81, 160 | Headings, columns, primary button, architectural rules |
| Pantone P 73-7 C | #D83E7F | 216, 62, 127 | Sparse ornament, spam plaque edges and warning symbol |
| Added neutral | #252A30 | 37, 42, 48 | Body text and dark spam verdict |

These are chosen screen approximations, **not certified Pantone conversions**. Public references disagree across print and display standards. The blue HEX is used literally (RGB 0,81,160), rather than copying the slightly inconsistent RGB printed alongside it in the cited manual. The entire custom palette is centralized at the top of `styles.css`; other CSS colors derive from those variables or subtle transparency. Native Streamlit controls use its light theme.

Sources consulted:

- P 3-9 C approximation: [MIND 24-7 brand guide](https://d7a3216312da6f8c5faa-a6c4a22c6d23d8694e5e3f94c3d57dde.ssl.cf2.rackcdn.com/e6c2cc4e6cce4a5787e10ba92eac8f02_MIND-24-7-Brand-Guide.pdf).
- P 104-8 C approximation: [Interreg 30 years brand manual](https://www.interreg-alcotra.eu/sites/default/files/upload/manuale_30_anni_interreg.pdf).
- P 73-7 C: [Pantone China color entry](https://www.pantonecn.com/connect/P-73-7-C).
- [Pantone's screen-simulation qualification](https://www.pantone.com/na/en-us/color-finder/p-3-9-c).

Small labels and body text use blue/charcoal on parchment, rather than rose text on parchment. **⚠ SPAM** and **✓ NOT SPAM** communicate results with icons and words, not color alone. Keyboard focus is visible and buttons have minimum 44px height. A mobile media query reduces padding, scales headings and wraps ledger rows.

Features: large message input, Check Message button, three clickable examples, calibrated confidence, vocabulary-empty abstention, ten-entry session ledger with clear action, CSV upload/column selection/export, and a model metrics dashboard. CSV is UTF-8, limited to 5 MB/5,000 rows and 10,000 characters per message. Empty cells are retained as abstentions. Exported formula-like messages are prefixed with an apostrophe for spreadsheet safety. User message content is HTML-escaped in the ledger. Editing input hides stale results.

## 6. Validation and practical limits

Six tests passed: split isolation, exact saved-model/test-probability reproduction, unsupported-input abstention, batch/export behavior, batch limits, and interactive Streamlit flows. The UI flow covers blank inputs, both verdicts, clickable examples, HTML escaping, stale-result hiding, history truncation and clearing. The complete notebook executed successfully using IPython in-process because the host prohibits kernel/server sockets; outputs and the matrix image are embedded in the saved notebook.

**Browser visual QA was not available:** this host has no browser renderer and blocks server sockets. Streamlit AppTest validates application behavior but does not verify CSS rendering or the actual upload widget in desktop/mobile browsers. Batch helper logic is tested directly. This limitation is explicit rather than claiming a browser review that did not occur.

The most useful next model validation is an independently collected, labeled set of recent SMS scams and legitimate messages, including the user's expected languages. This model does not inspect websites, authenticate senders or guarantee that NOT SPAM messages are safe. Checks remain in session memory and are not persisted or used for training by the application; when deployed remotely they are processed on that server.

### UI abstention and metric coverage

The classifier metrics include all 1,025 held-out messages. Two ham texts (`hanks lotsly!` and `Erutupalam thandiyachu`) have no learned vocabulary; the underlying model predicts ham but the UI returns UNABLE TO CLASSIFY. UI verdict coverage is **1,023 / 1,025 = 99.80%**. On classified messages the matrix is `[[895,3],[13,112]]`; spam precision, recall and F1 are unchanged. Saved raw probabilities are verified across all 1,025 messages; shared UI inference is additionally checked on the 1,023 supported messages.
