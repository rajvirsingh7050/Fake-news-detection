import joblib
import pandas as pd
import streamlit as st
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from verify_news import build_verifier


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
TRUE_DATA_PATH = DATA_DIR / "True.csv"
FAKE_DATA_PATH = DATA_DIR / "Fake.csv"
MODEL_PATH = PROJECT_DIR / "models" / "fake_news_model.joblib"


st.set_page_config(
    page_title="News Authenticity Analyzer",
    page_icon="N",
    layout="wide",
)


def load_training_data():
    missing = [
        str(path)
        for path in (TRUE_DATA_PATH, FAKE_DATA_PATH)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing required dataset file(s): " + ", ".join(missing)
        )

    true_data = pd.read_csv(TRUE_DATA_PATH)
    fake_data = pd.read_csv(FAKE_DATA_PATH)

    required_columns = {"title", "text"}
    for path, data in ((TRUE_DATA_PATH, true_data), (FAKE_DATA_PATH, fake_data)):
        missing_columns = required_columns - set(data.columns)
        if missing_columns:
            raise ValueError(
                f"{path.name} is missing required columns: "
                + ", ".join(sorted(missing_columns))
            )

    true_data = true_data[["title", "text"]].copy()
    fake_data = fake_data[["title", "text"]].copy()
    true_data["label"] = 1
    fake_data["label"] = 0

    data = pd.concat([true_data, fake_data], ignore_index=True)
    data["title"] = data["title"].fillna("").astype(str)
    data["text"] = data["text"].fillna("").astype(str)
    data["article"] = (
        data["title"].str.strip() + "\n" + data["text"].str.strip()
    ).str.strip()
    data = data[data["article"].str.len() > 0]
    return data


@st.cache_resource
def train_model_from_dataset():
    data = load_training_data()
    train_text, test_text, train_labels, test_labels = train_test_split(
        data["article"],
        data["label"],
        test_size=0.2,
        random_state=42,
        stratify=data["label"],
    )

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_df=0.95,
                    sublinear_tf=True,
                    max_features=100_000,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(train_text, train_labels)
    predictions = pipeline.predict(test_text)

    metrics = {
        "accuracy": accuracy_score(test_labels, predictions),
        "macro_f1": f1_score(test_labels, predictions, average="macro"),
        "training_rows": len(train_labels),
        "test_rows": len(test_labels),
        "fake_rows": int((data["label"] == 0).sum()),
        "real_rows": int((data["label"] == 1).sum()),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "true_source": str(TRUE_DATA_PATH),
            "fake_source": str(FAKE_DATA_PATH),
            "metrics": metrics,
        },
        MODEL_PATH,
    )
    return pipeline, metrics


def ml_prediction(pipeline, article_text):
    prediction_text = article_text.strip()
    predicted_label = int(pipeline.predict([prediction_text])[0])
    probabilities = dict(
        zip(
            pipeline.classes_.tolist(),
            pipeline.predict_proba([prediction_text])[0],
        )
    )
    probability = float(probabilities[predicted_label])
    return predicted_label, probability, probabilities


def compare_results(ml_label, verdict):
    verdict_to_ml = {
        "Supported": 1,
        "Contradicted": 0,
        "Misleading / Out of Context": None,
        "Insufficient Evidence": None,
    }
    expected = verdict_to_ml.get(verdict)
    if expected is None:
        return "Caution - independent review needed"
    return "Agreement" if ml_label == expected else "Disagreement"


st.title("News Authenticity Analyzer")
st.caption("ML classification trained from local data, compared with live fact-check evidence.")

with st.spinner("Training the model from data/True.csv and data/Fake.csv..."):
    try:
        pipeline, _ = train_model_from_dataset()
    except Exception as error:
        pipeline = None
        st.error(f"Model setup failed: {error}")

st.subheader("Analyze a news item")
article_text = st.text_area("News text", height=240)

if st.button("Run both analyses", type="primary", disabled=pipeline is None):
    if not article_text.strip():
        st.error("Enter the news text.")
    else:
        ml_label, ml_probability, probabilities = ml_prediction(
            pipeline,
            article_text,
        )
        ml_name = "Real" if ml_label == 1 else "Fake"
        ml_color = "green" if ml_label == 1 else "red"

        st.markdown("### Combined result")
        left, middle, right = st.columns(3)

        with left:
            st.markdown("**ML prediction**")
            st.markdown(
                f"<h2 style='color:{ml_color}'>{ml_name}</h2>",
                unsafe_allow_html=True,
            )
            st.metric("Prediction confidence", f"{ml_probability:.1%}")
            st.bar_chart(
                pd.Series(
                    {
                        "Fake": probabilities.get(0, 0),
                        "Real": probabilities.get(1, 0),
                    }
                )
            )

        with middle:
            st.markdown("**Live fact check**")
            try:
                verify_news = build_verifier()
                with st.spinner("Searching news sources and evaluating evidence..."):
                    verdict = verify_news(article_text.strip())

                verdict_name = verdict.verdict
                verdict_color = {
                    "Supported": "green",
                    "Contradicted": "red",
                    "Misleading / Out of Context": "orange",
                    "Insufficient Evidence": "gray",
                }.get(verdict_name, "blue")
                st.markdown(
                    f"<h3 style='color:{verdict_color}'>{verdict_name}</h3>",
                    unsafe_allow_html=True,
                )
                st.metric("Fact-check confidence", verdict.confidence)
                st.write(verdict.reasoning)

                if verdict.key_sources:
                    st.markdown("**Key sources**")
                    for source in verdict.key_sources:
                        st.markdown(f"- {source}")

                comparison = compare_results(ml_label, verdict_name)
            except Exception as error:
                comparison = "Not compared - fact check unavailable"
                st.error(f"Fact check could not run: {error}")

        with right:
            st.markdown("**Comparison**")
            if comparison == "Agreement":
                st.success(comparison)
            elif comparison.startswith("Disagreement"):
                st.warning(comparison)
            else:
                st.info(comparison)

            st.markdown(
                "ML assesses writing patterns; the fact check evaluates "
                "retrieved evidence. Use both as decision support, not as "
                "a sole verdict."
            )