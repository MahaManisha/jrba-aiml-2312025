import re
import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed",
]


def clean_text(text):
    """Lowercase, keep only a-z, 0-9, and spaces, squeeze spaces, and strip."""
    cleaned = re.sub(r"[^a-z0-9 ]", " ", str(text).lower())
    return re.sub(r" +", " ", cleaned).strip()


def build_text_model():
    """Return the TF-IDF + MultinomialNB text classification pipeline."""
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
            ("nb", MultinomialNB(alpha=0.1)),
        ]
    )


# AI-assisted (ChatGPT), checked by me
def train_and_evaluate(df):
    """Split 75/25 stratified, train on training rows, and evaluate on test rows."""
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42,
    )
    model = build_text_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 3),
        "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 3),
    }
    return model, metrics, X_test, y_test


# AI-assisted (ChatGPT), checked by me
def top_words(model, category, n=5):
    """Return the n highest-scoring words/bigrams for a category."""
    tfidf = model.named_steps["tfidf"]
    nb = model.named_steps["nb"]
    features = tfidf.get_feature_names_out()
    cat_idx = list(nb.classes_).index(category)
    scores = nb.feature_log_prob_[cat_idx]
    ranked = sorted(zip(features, scores), key=lambda item: (-item[1], item[0]))
    return [word for word, _ in ranked[:n]]


# AI-assisted (ChatGPT), checked by me
def predict_ticket(model, text, min_confidence=0.5):
    """Predict ticket category and route low-confidence text to human support."""
    probs = model.predict_proba([text])[0]
    best_idx = int(probs.argmax())
    confidence = float(probs[best_idx])

    if confidence < min_confidence:
        return "needs_human", round(confidence, 2)

    return str(model.classes_[best_idx]), round(confidence, 2)


# AI-assisted (ChatGPT), checked by me
def main(argv=None):
    """CLI entry point for classifying a support ticket."""
    args = sys.argv[1:] if argv is None else argv
    if not args or not str(args[0]).strip():
        print('Usage: python tickets.py "<ticket text>"', file=sys.stderr)
        return 1

    text = " ".join(args)
    df = pd.read_csv("data/tickets.csv")
    model = build_text_model()
    model.fit(df["text"], df["category"])

    category, prob = predict_ticket(model, text)
    if category == "needs_human":
        print(f"needs_human ({prob:.2f}) - send to a support agent")
    else:
        print(f"{category} ({prob:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
