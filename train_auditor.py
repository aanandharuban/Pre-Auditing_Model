"""Rebuild the deployable model and print a held-out evaluation report."""
import json
import joblib

from audit_model import DATA_PATH, BASE_DIR, train_model


def main():
    bundle, metrics = train_model(DATA_PATH)
    joblib.dump(bundle, BASE_DIR / "audit_model.joblib")
    (BASE_DIR / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("Saved audit_model.joblib and model_metrics.json")


if __name__ == "__main__":
    main()
