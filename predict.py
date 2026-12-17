"""Inference shared by the notebook, CLI and Streamlit app."""
from pathlib import Path
import json
import joblib
import numpy as np
from preprocessing import preprocess

ROOT = Path(__file__).resolve().parent

def load_artifacts():
    # Only load locally generated/trusted joblib files.
    model = joblib.load(ROOT / 'artifacts/model.pkl')
    vectorizer = joblib.load(ROOT / 'artifacts/vectorizer.pkl')
    metrics = json.loads((ROOT / 'artifacts/metrics.json').read_text())
    return model, vectorizer, metrics

def predict_messages(messages, model, vectorizer):
    cleaned = [preprocess(m) for m in messages]
    vectors = vectorizer.transform(cleaned)
    probabilities = model.predict_proba(vectors)
    spam_index = list(model.classes_).index(1)
    result = []
    for i, message in enumerate(messages):
        if not str(message).strip() or not cleaned[i] or vectors[i].nnz == 0:
            result.append({'message': str(message), 'label': 'UNABLE TO CLASSIFY',
                           'confidence': None, 'spam_probability': None})
            continue
        p = float(probabilities[i, spam_index])
        result.append({'message': str(message), 'label': 'SPAM' if p >= .5 else 'NOT SPAM',
                       'confidence': max(p, 1-p), 'spam_probability': p})
    return result

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('message')
    args = parser.parse_args()
    model, vectorizer, _ = load_artifacts()
    print(json.dumps(predict_messages([args.message], model, vectorizer)[0], indent=2))
