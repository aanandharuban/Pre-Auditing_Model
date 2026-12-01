# LedgerLens — Audit-AI Pro

A web prototype for auditor-led invoice and ledger screening. It accepts one transaction or a CSV ledger, reviews business purpose, weekday/weekend timing and amount plausibility, estimates review priority, shows charts and rule flags, identifies possible duplicates within a batch, retrieves similar labeled demo examples, and exports results.

## Run locally

Use Python 3.10 or 3.11. The checked-in `venv` was created on another machine and should not be reused.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python app.py
```

Open <http://127.0.0.1:5000>. Three models train from `master_audit_dataset.csv` and `purpose_training_data.csv` on startup, so a model pickle is not required to launch. `GET /health` reports service readiness. CSV inputs can use common headings such as `Amount`, `Total`, `Voucher_Date`, `Date`, `Particulars`, `Description`, `Vendor`, or `Party`. Amount is required. Add a `Purpose`, `Business_Purpose`, or `Expense_Purpose` column for purpose classification; otherwise the app uses narration as a fallback. The sample ledger is available from the page.

To explicitly rebuild the model and print its held-out metrics:

```powershell
python train_auditor.py
```

To improve the purpose and amount models, add auditor-reviewed rows to `purpose_training_data.csv` with these columns: `Purpose`, `Category` (`Business`, `Personal`, `Mixed`, or `Unclear`), `Amount_INR`, and `Amount_Reasonable` (`1` when consistent with reviewed examples, `0` when unusual). Add a corresponding labeled transaction to `master_audit_dataset.csv` for fraud-model training (`Is_Fraud` 0/1). Restart the app or rerun the training command after changing either file. Do not label examples based only on the model's prior prediction.

## Deploy

The included `Procfile` starts Gunicorn. Push the repository to a Git host and create a Python web service with build command `pip install -r requirements.txt` and start command `gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120`. The service uses a single worker because training currently happens once when the app process starts. It needs outbound access only to install packages at build time; user ledger data is processed in memory and isn't written to disk.

For a platform with a read-only filesystem, model artifact writes are optional. Inference uses the freshly trained in-memory model either way. Keep CSV uploads below the configured 12 MB request limit and 20,000 rows.

## Model and evaluation

The transaction model learns from `Is_Fraud`. A purpose classifier learns the `Category` labels in `purpose_training_data.csv`; an amount classifier learns `Amount_Reasonable` from the same table using the stated purpose and amount. The date is parsed as weekday/weekend and supplied as a model feature and timing context. Final review score combines the learned fraud score, a purpose-class signal, the learned amount anomaly score, and a small weekend context signal. Personal purpose is a policy risk; mixed or unclear purpose is sent for review. Generic invoice-number narration is treated as unclear instead of inheriting the model class prior. Business purpose contributions are not added as risk when the model predicts Business, which prevents weak non-business probabilities from making nearly every row medium risk. `train_auditor.py` reports holdout metrics for the three tasks. The included labels are a small synthetic starter set, not auditor-verified evidence; replace or expand them with representative reviewed cases before relying on predictions.

The included fraud labels are generated demonstration labels, not verified audit outcomes. Holdout metrics on synthetic data do not establish field performance. Use representative, independently reviewed labels and a time-based or client-grouped validation set before relying on this for operational decisions. A score prioritizes human review; it cannot establish whether a bill is real or fake.

## Retrieval (RAG-style context)

The app uses local TF-IDF similarity to retrieve up to three purpose examples from `purpose_training_data.csv`. It displays the example text, similarity, purpose category, and amount label. This is a retrieval layer, not a generative AI system or authoritative audit evidence. No external model or API key is required.

## Main files

- `app.py` — Flask web application, upload API, results dashboard, and CSV export.
- `audit_model.py` — shared cleaning, feature engineering, training, scoring, and local retrieval.
- `train_auditor.py` — explicit reproducible model build and holdout report.
- `master_audit_dataset.csv` — included synthetic training data.
- `purpose_training_data.csv` — labeled purpose and amount examples used to train the additional classifiers.
- `client_ledger_demo.csv` — sample CSV ledger.

## TallyPrime voucher import

The dashboard's Tally import uses TallyPrime's local HTTP/XML gateway (default `http://127.0.0.1:9000`) to read vouchers for a selected date range. In TallyPrime, enable the HTTP server in **F1 → Settings → Advanced Configuration**, open the company to audit, then run this web service on the same Windows machine as Tally. If needed, set `TALLY_URL` and `TALLY_COMPANY` before starting the service. This is read-only; it does not create or edit vouchers. A cloud-hosted copy cannot reach Tally on an auditor's computer by using localhost; use a securely deployed Tally-side TDL connector for that topology. See [Tally XML integration](https://help.tallysolutions.com/xml-integration/).

Entries imported through this path include their Tally voucher identifiers and are labeled as Tally-sourced. Manual and CSV rows are labeled unverified. This prevents the dashboard from presenting typed fields as portal-verified, but a Tally entry can still contain a false claim or false bill: require the original invoice, supplier verification, and independent approval. Tally-side TDL can enforce entry validation and maker-checker workflows; this prototype does not block voucher saves.

The disposition now has three outcomes: **Safe**, **Review**, and **Risk**. A learned Personal purpose class is treated as a business-policy risk even if the amount is ordinary; mixed/unclear purpose, missing date, or elevated model scores go to review. Weekend timing adds context and a small score contribution, but does not alone force review and is not evidence of fraud. The chart and row details show the source, component scores, and reason.
