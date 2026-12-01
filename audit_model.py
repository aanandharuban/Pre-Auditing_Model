"""Consistent, reproducible training and inference for Audit-AI Pro.

The bundled ledger is synthetic demonstration data. Its scores are useful for
demonstrating workflow and feature engineering, not for making real audit
decisions without representative, independently reviewed labels.
"""
from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             accuracy_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "master_audit_dataset.csv"
PURPOSE_DATA_PATH = BASE_DIR / "purpose_training_data.csv"


def _clean_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Map common ledger headings to the small canonical input schema."""
    df = frame.copy()
    normalized = {re.sub(r"[^a-z0-9]", "", str(c).lower()): c for c in df.columns}
    aliases = {
        "Date": ("date", "voucherdate", "transactiondate", "billdate"),
        "Total": ("total", "amount", "value", "amt", "invoiceamount"),
        "Narration": ("narration", "description", "memo", "details"),
        "Party": ("party", "partyname", "vendor", "vendorname", "supplier", "ledger", "name"),
        "Purpose": ("purpose", "businesspurpose", "expensepurpose", "purposeofexpense", "businessreason"),
    }
    if "particulars" in normalized and ("description" in normalized or "narration" in normalized):
        aliases["Party"] += ("particulars",)
    for canonical, choices in aliases.items():
        if canonical not in df.columns:
            match = next((normalized[key] for key in choices if key in normalized), None)
            if match is not None:
                df[canonical] = df[match]
    if "Total" not in df.columns:
        raise ValueError("Could not find an amount column. Use Amount, Total, or Value.")
    for column, default in (("Date", ""), ("Narration", ""), ("Party", "Unknown")):
        if column not in df.columns:
            particulars = normalized.get("particulars")
            if column == "Narration" and particulars is not None and "description" not in normalized and "narration" not in normalized:
                df[column] = df[particulars]
            else:
                df[column] = default
    df["Total"] = pd.to_numeric(df["Total"].astype(str).str.replace(",", "", regex=False)
                                .str.replace("₹", "", regex=False), errors="coerce")
    df["Narration"] = df["Narration"].fillna("").astype(str)
    df["Party"] = df["Party"].fillna("Unknown").astype(str)
    if "Purpose" not in df.columns:
        df["Purpose"] = df["Narration"]
    df["Purpose"] = df["Purpose"].fillna("").astype(str)
    return df


def _date_review(value) -> tuple[str, str]:
    date = pd.to_datetime(value, errors="coerce")
    if pd.isna(date):
        return "Unknown", "Date missing or invalid; timing could not be checked"
    if date.dayofweek >= 5:
        return "Weekend", "Weekend transaction; confirm purpose and approval context"
    return "Weekday", "Weekday transaction"


def _features(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    df = _clean_frame(frame)
    amount = df["Total"].fillna(0).clip(lower=0)
    dates = pd.to_datetime(df["Date"], errors="coerce")
    daily_count = df.groupby([dates.dt.strftime("%Y-%m-%d").fillna("unknown"),
                              df["Party"].str.lower()])["Total"].transform("size")
    daily_total = df.assign(_date=dates.dt.strftime("%Y-%m-%d").fillna("unknown"))\
        .groupby(["_date", df["Party"].str.lower()])["Total"].transform("sum")
    exact_count = df.assign(_date=dates.dt.strftime("%Y-%m-%d").fillna("unknown"),
                            _party=df["Party"].str.lower(), _amount=amount.round(2))\
        .groupby(["_date", "_party", "_amount"])["Total"].transform("size")
    text = df["Narration"].str.lower()
    nums = pd.DataFrame({
        "log_amount": np.log1p(amount),
        "is_round_1000": (amount.mod(1000).abs() < 0.01).astype(float),
        "is_round_100": (amount.mod(100).abs() < 0.01).astype(float),
        "quarter_end_month": dates.dt.month.isin([3, 6, 9, 12]).fillna(False).astype(float),
        "weekend": dates.dt.dayofweek.isin([5, 6]).fillna(False).astype(float),
        "vendor_daily_count": daily_count.clip(upper=20).astype(float),
        "vendor_daily_total_log": np.log1p(daily_total.fillna(amount).clip(lower=0)),
        "same_vendor_date_amount_count": exact_count.clip(upper=20).astype(float),
        "amount_missing": df["Total"].isna().astype(float),
    }, index=df.index)
    text_docs = (df["Purpose"].fillna("").astype(str).str.strip() + " " +
                 df["Narration"].fillna("").astype(str).str.strip()).str.strip().tolist()
    return nums, text_docs


def _purpose_amount_features(text_matrix, purpose_probabilities, amounts, scaler, fit=False):
    """Use learned purpose text, category probabilities and amount for plausibility."""
    numeric_amount = pd.to_numeric(pd.Series(amounts), errors="coerce").fillna(0).clip(lower=0)
    log_amount = np.log1p(numeric_amount.to_numpy()).reshape(-1, 1)
    amount_scaled = scaler.fit_transform(log_amount) if fit else scaler.transform(log_amount)
    probabilities = np.asarray(purpose_probabilities)
    interactions = probabilities * amount_scaled
    numeric = np.hstack([amount_scaled, probabilities, interactions])
    return hstack([text_matrix, csr_matrix(numeric)]).tocsr()


def train_model(data_path: Path = DATA_PATH) -> tuple[dict, dict]:
    """Train fraud, purpose, and amount models from their labeled CSV datasets."""
    data = pd.read_csv(data_path)
    if "Is_Fraud" not in data:
        raise ValueError("Training data must include the Is_Fraud target column.")
    labels = pd.to_numeric(data["Is_Fraud"], errors="coerce")
    valid = labels.isin([0, 1])
    data = data.loc[valid].reset_index(drop=True)
    y = labels.loc[valid].astype(int).to_numpy()
    if len(np.unique(y)) != 2 or min(np.bincount(y)) < 5:
        raise ValueError("Training data needs at least five examples of each label.")

    indices = np.arange(len(data))
    train_idx, test_idx = train_test_split(indices, test_size=0.2,
                                            random_state=42, stratify=y)
    x_train, text_train = _features(data.iloc[train_idx])
    x_test, text_test = _features(data.iloc[test_idx])
    scaler = StandardScaler()
    num_train = scaler.fit_transform(x_train)
    num_test = scaler.transform(x_test)
    vectorizer = TfidfVectorizer(max_features=250, ngram_range=(1, 2),
                                 min_df=2, max_df=0.98, sublinear_tf=True,
                                 strip_accents="unicode")
    txt_train = vectorizer.fit_transform(text_train)
    txt_test = vectorizer.transform(text_test)
    # Preserve the training prevalence so predict_proba remains interpretable
    # as a ranking score instead of a reweighted class-prior estimate.
    model = LogisticRegression(C=0.25, class_weight=None, max_iter=1500,
                               solver="liblinear", random_state=42)
    model.fit(hstack([csr_matrix(num_train), txt_train]), y[train_idx])
    probabilities = model.predict_proba(hstack([csr_matrix(num_test), txt_test]))[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "rows": int(len(y)), "train_rows": int(len(train_idx)), "test_rows": int(len(test_idx)),
        "positive_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y[test_idx], probabilities)),
        "average_precision": float(average_precision_score(y[test_idx], probabilities)),
        "balanced_accuracy": float(balanced_accuracy_score(y[test_idx], predictions)),
        "precision": float(precision_score(y[test_idx], predictions, zero_division=0)),
        "recall": float(recall_score(y[test_idx], predictions, zero_division=0)),
        "training_data_note": "Synthetic demonstration dataset; scores do not establish real-world performance.",
    }

    purpose_data = pd.read_csv(PURPOSE_DATA_PATH)
    needed = {"Purpose", "Category", "Amount_INR", "Amount_Reasonable"}
    if not needed.issubset(purpose_data.columns):
        raise ValueError(f"Purpose training data must contain: {', '.join(sorted(needed))}")
    purpose_data["Purpose"] = purpose_data["Purpose"].fillna("").astype(str)
    purpose_data["Category"] = purpose_data["Category"].fillna("").astype(str).str.strip().str.title()
    purpose_data["Amount_INR"] = pd.to_numeric(purpose_data["Amount_INR"], errors="coerce")
    purpose_data["Amount_Reasonable"] = pd.to_numeric(purpose_data["Amount_Reasonable"], errors="coerce")
    purpose_data = purpose_data.dropna(subset=["Amount_INR", "Amount_Reasonable"])
    category_counts = purpose_data["Category"].value_counts()
    if len(category_counts) < 2 or category_counts.min() < 5:
        raise ValueError("Purpose training data needs at least five labeled examples per category.")
    if not purpose_data["Amount_Reasonable"].isin([0, 1]).all():
        raise ValueError("Amount_Reasonable labels must be 0 or 1.")
    if purpose_data["Amount_Reasonable"].value_counts().min() < 5:
        raise ValueError("Amount training data needs at least five examples of both labels.")
    category_y = purpose_data["Category"].to_numpy()
    amount_y = purpose_data["Amount_Reasonable"].astype(int).to_numpy()
    purpose_idx = np.arange(len(purpose_data))
    purpose_train_idx, purpose_test_idx = train_test_split(
        purpose_idx, test_size=0.2, random_state=42, stratify=category_y)

    purpose_vectorizer = TfidfVectorizer(max_features=1200, ngram_range=(1, 2),
                                          min_df=1, sublinear_tf=True,
                                          strip_accents="unicode")
    purpose_text_train = purpose_vectorizer.fit_transform(
        purpose_data.iloc[purpose_train_idx]["Purpose"])
    purpose_text_test = purpose_vectorizer.transform(
        purpose_data.iloc[purpose_test_idx]["Purpose"])
    purpose_classifier = LogisticRegression(C=0.5, class_weight="balanced",
                                             max_iter=2000, random_state=42)
    purpose_classifier.fit(purpose_text_train, category_y[purpose_train_idx])
    purpose_prob_train = purpose_classifier.predict_proba(purpose_text_train)
    purpose_prob_test = purpose_classifier.predict_proba(purpose_text_test)

    amount_scaler = StandardScaler()
    amount_train_matrix = _purpose_amount_features(
        purpose_text_train, purpose_prob_train,
        purpose_data.iloc[purpose_train_idx]["Amount_INR"], amount_scaler, fit=True)
    amount_test_matrix = _purpose_amount_features(
        purpose_text_test, purpose_prob_test,
        purpose_data.iloc[purpose_test_idx]["Amount_INR"], amount_scaler)
    amount_classifier = RandomForestClassifier(n_estimators=300, max_depth=3,
                                                min_samples_leaf=2, class_weight="balanced",
                                                random_state=42, n_jobs=1)
    amount_classifier.fit(amount_train_matrix, amount_y[purpose_train_idx])
    amount_predictions = amount_classifier.predict(amount_test_matrix)
    amount_test_y = amount_y[purpose_test_idx]
    amount_probabilities = amount_classifier.predict_proba(amount_test_matrix)[:,
        int(np.flatnonzero(amount_classifier.classes_ == 1)[0])]
    purpose_predictions = purpose_classifier.predict(purpose_text_test)
    metrics.update({
        "purpose_examples": int(len(purpose_data)),
        "purpose_holdout_rows": int(len(purpose_test_idx)),
        "purpose_holdout_accuracy": float(accuracy_score(category_y[purpose_test_idx], purpose_predictions)),
        "purpose_holdout_balanced_accuracy": float(balanced_accuracy_score(
            category_y[purpose_test_idx], purpose_predictions)),
        "amount_examples": int(len(purpose_data)),
        "amount_holdout_rows": int(len(purpose_test_idx)),
        "amount_holdout_accuracy": float(accuracy_score(amount_test_y, amount_predictions)),
        "amount_holdout_balanced_accuracy": float(balanced_accuracy_score(
            amount_test_y, amount_predictions)),
        "amount_holdout_precision": float(precision_score(amount_test_y, amount_predictions, zero_division=0)),
        "amount_holdout_recall": float(recall_score(amount_test_y, amount_predictions, zero_division=0)),
        "amount_holdout_roc_auc": float(roc_auc_score(amount_test_y, amount_probabilities)),
        "purpose_training_note": "Hand-labeled synthetic examples; replace or expand with auditor-reviewed cases.",
    })

    # Retrain the deployable estimator on all labeled examples only after the
    # untouched holdout has been scored. Vectorizer/scaler are refit as well.
    all_nums, all_text = _features(data)
    final_scaler = StandardScaler()
    all_num_matrix = final_scaler.fit_transform(all_nums)
    final_vectorizer = TfidfVectorizer(max_features=250, ngram_range=(1, 2),
                                       min_df=2, max_df=0.98, sublinear_tf=True,
                                       strip_accents="unicode")
    all_text_matrix = final_vectorizer.fit_transform(all_text)
    final_model = LogisticRegression(C=0.25, class_weight=None, max_iter=1500,
                                     solver="liblinear", random_state=42)
    final_model.fit(hstack([csr_matrix(all_num_matrix), all_text_matrix]), y)

    all_purpose_text = purpose_vectorizer.fit_transform(purpose_data["Purpose"])
    final_purpose_classifier = LogisticRegression(C=0.5, class_weight="balanced",
                                                   max_iter=2000, random_state=42)
    final_purpose_classifier.fit(all_purpose_text, category_y)
    all_purpose_probabilities = final_purpose_classifier.predict_proba(all_purpose_text)
    final_amount_scaler = StandardScaler()
    all_amount_matrix = _purpose_amount_features(
        all_purpose_text, all_purpose_probabilities, purpose_data["Amount_INR"],
        final_amount_scaler, fit=True)
    final_amount_classifier = RandomForestClassifier(n_estimators=300, max_depth=3,
                                                      min_samples_leaf=2, class_weight="balanced",
                                                      random_state=42, n_jobs=1)
    final_amount_classifier.fit(all_amount_matrix, amount_y)
    bundle = {"model": final_model, "scaler": final_scaler,
              "vectorizer": final_vectorizer,
              "purpose_model": final_purpose_classifier,
              "purpose_vectorizer": purpose_vectorizer,
              "amount_model": final_amount_classifier,
              "amount_scaler": final_amount_scaler,
              "feature_version": 2}
    return bundle, metrics


def score_frame(frame: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Score ledger rows consistently with training; preserve original columns."""
    clean = _clean_frame(frame)
    nums, narrations = _features(clean)
    numeric = bundle["scaler"].transform(nums)
    text = bundle["vectorizer"].transform(narrations)
    matrix = hstack([csr_matrix(numeric), text])
    out = clean.copy()
    out["Model_Score"] = bundle["model"].predict_proba(matrix)[:, 1]
    purpose_documents = (out["Purpose"].str.strip() + " " + out["Narration"].str.strip()).str.strip()
    purpose_text = bundle["purpose_vectorizer"].transform(purpose_documents.tolist())
    purpose_probabilities = bundle["purpose_model"].predict_proba(purpose_text)
    purpose_classes = bundle["purpose_model"].classes_
    purpose_indices = purpose_probabilities.argmax(axis=1)
    out["Purpose_Class"] = purpose_classes[purpose_indices]
    purpose_confidence = purpose_probabilities.max(axis=1)
    personal_indices_for_gate = [i for i, label in enumerate(purpose_classes) if label == "Personal"]
    low_confidence_personal = (out["Purpose_Class"].eq("Personal") &
                               (purpose_probabilities[:, personal_indices_for_gate[0]] < 0.40)) if personal_indices_for_gate else np.zeros(len(out), dtype=bool)
    out.loc[low_confidence_personal, "Purpose_Class"] = "Unclear"
    # An empty TF-IDF vector means the narration has no vocabulary the model
    # learned (for example, only an invoice number). The class prior is not
    # evidence that such a transaction is personal or business.
    no_purpose_signal = np.asarray(purpose_text.getnnz(axis=1)).ravel() == 0
    out.loc[no_purpose_signal, "Purpose_Class"] = "Unclear"
    personal_indices = [i for i, label in enumerate(purpose_classes) if label == "Personal"]
    personal_probability = (purpose_probabilities[:, personal_indices[0]]
                            if personal_indices else np.zeros(len(out)))
    # Only a confidently predicted policy class contributes directly to the
    # combined score. Raw probability mass on every non-Business class made
    # ordinary, unfamiliar business narrations look medium risk by default.
    out["Policy_Score"] = np.select(
        [out["Purpose_Class"].eq("Personal"), out["Purpose_Class"].eq("Mixed")],
        [personal_probability, 0.45], default=0.0)
    out.loc[no_purpose_signal | low_confidence_personal, "Policy_Score"] = 0.0
    amount_matrix = _purpose_amount_features(
        purpose_text, purpose_probabilities, out["Total"], bundle["amount_scaler"])
    amount_classes = bundle["amount_model"].classes_
    reasonable_idx = int(np.flatnonzero(amount_classes == 1)[0])
    amount_probabilities = bundle["amount_model"].predict_proba(amount_matrix)
    unusual_idx = int(np.flatnonzero(amount_classes == 0)[0])
    # Use the classifier's positive margin over the reasonable class. This
    # keeps a slight majority for "consistent" from becoming a review flag.
    out["Amount_Check_Score"] = np.maximum(
        0.0, amount_probabilities[:, unusual_idx] - amount_probabilities[:, reasonable_idx])
    out["Amount_Confidence"] = amount_probabilities.max(axis=1)
    amount_predictions = bundle["amount_model"].predict(amount_matrix)
    out["Amount_Check"] = np.where(amount_predictions == 1,
                                   "Consistent with labeled examples",
                                   "Unusual compared with labeled examples")
    purpose_confidence = purpose_confidence.copy()
    purpose_confidence[no_purpose_signal | low_confidence_personal] = 0.0
    out["Policy_Reason"] = [f"Purpose model: {label} ({confidence:.0%} model score)"
                            for label, confidence in zip(out["Purpose_Class"], purpose_confidence)]
    date_reviews = [_date_review(value) for value in out["Date"]]
    out["Date_Type"] = [review[0] for review in date_reviews]
    out["Date_Review"] = [review[1] for review in date_reviews]
    out["Timing_Score"] = np.where(out["Date_Type"].eq("Weekend"), 0.10,
                                   np.where(out["Date_Type"].eq("Unknown"), 0.15, 0.0))
    out["Risk_Score"] = out[["Model_Score", "Policy_Score", "Amount_Check_Score", "Timing_Score"]].max(axis=1)
    # A purpose model's category is actionable even when transaction fraud
    # patterns and amount plausibility look ordinary: a personal expense is
    # still a policy risk when charged to a business ledger.
    personal = out["Purpose_Class"].eq("Personal")
    needs_review = out["Purpose_Class"].isin(["Mixed", "Unclear"]) | out["Date_Type"].eq("Unknown")
    out["Risk_Level"] = np.select([personal | out["Risk_Score"].ge(0.65),
                                   needs_review | out["Risk_Score"].ge(0.30)],
                                  ["Risk", "Review"], default="Safe")
    out["Disposition_Reason"] = np.select(
        [personal, out["Date_Type"].eq("Unknown"), out["Date_Type"].eq("Weekend"),
         out["Purpose_Class"].isin(["Mixed", "Unclear"]), out["Amount_Check_Score"].ge(0.2),
         out["Model_Score"].ge(0.65)],
        ["Personal purpose is not an ordinary business expense",
         "Date missing or invalid", "Weekend timing noted for context",
         "Purpose is mixed or unclear", "Amount differs from labeled examples",
         "Fraud-pattern model score is high"], default="No strong risk signal in the supplied fields")
    if "Source_System" not in out:
        out["Source_System"] = "Unverified manual or CSV entry"
    out["Source_Trust"] = np.where(out["Source_System"].eq("Tally"),
                                    "Imported from Tally; receipt not verified",
                                    "Unverified input")
    out["Review_Flags"] = [", ".join(_flags(row)) for _, row in out.iterrows()]
    out["Review_Flags"] += ", " + out["Policy_Reason"] + ", " + out["Amount_Check"] + ", " + out["Date_Review"] + ", " + out["Disposition_Reason"]
    date_key = pd.to_datetime(out["Date"], errors="coerce").dt.strftime("%Y-%m-%d")
    duplicate = out["Total"].round(2).astype(str).str.cat(
        [out["Party"].str.lower(), date_key.fillna("")], sep="|")
    duplicate_mask = duplicate.duplicated(keep=False) & out["Total"].notna()
    out.loc[duplicate_mask, "Review_Flags"] += ", Possible duplicate in uploaded batch"
    return out


def _flags(row: pd.Series) -> list[str]:
    flags = []
    amount = row.get("Total")
    if pd.isna(amount):
        flags.append("Missing or invalid amount")
    if pd.isna(pd.to_datetime(row.get("Date"), errors="coerce")):
        flags.append("Missing or invalid date")
    if not flags:
        flags.append("No basic rule flag; review score in context")
    return flags


def retrieve_examples(frame: pd.DataFrame, bundle: dict, limit: int = 3) -> list[list[dict]]:
    """Retrieve nearest purpose examples and their training labels."""
    data = pd.read_csv(PURPOSE_DATA_PATH)
    if "Category" not in data:
        return [[] for _ in range(len(frame))]
    corpus = data["Purpose"].fillna("").astype(str)
    cleaned = _clean_frame(frame)
    query = (cleaned["Purpose"].str.strip() + " " + cleaned["Narration"].str.strip()).str.strip().tolist()
    vectorizer = bundle["purpose_vectorizer"]
    corpus_matrix = vectorizer.transform(corpus)
    query_matrix = vectorizer.transform(query)
    similarities = (query_matrix @ corpus_matrix.T).toarray()
    result = []
    for i, row in enumerate(similarities):
        top = np.argsort(row)[::-1][:limit]
        result.append([{"similarity": round(float(row[j]), 3),
                        "narration": str(data.iloc[j]["Purpose"])[:100],
                        "label": f"{data.iloc[j]['Category']} purpose; amount label: "
                                 f"{'consistent' if int(data.iloc[j]['Amount_Reasonable']) == 1 else 'unusual'}"}
                       for j in top if row[j] > 0])
    return result
