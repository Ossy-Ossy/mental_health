import os
import re
import joblib
import streamlit as st
import numpy as np
import pandas as pd
import torch
import spacy

from transformers import AutoModel, AutoTokenizer
# 1. STREAMLIT PAGE CONFIGURATION
st.set_page_config(
    page_title="Mental Health Status Detection",
    page_icon="🧠",
    layout="wide"
)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model_mental_health.joblib")
LABEL_ENCODER_PATH = os.path.join(
    BASE_DIR, "label_encoder_mental_health.joblib"
)
BERT_DIR = os.path.join(BASE_DIR, "bert_model_mental_health")
TOKENIZER_DIR = os.path.join(BASE_DIR, "tokenizer_mental_health")

# 2. LOAD THE EXISTING TRAINED ARTIFACTS
@st.cache_resource
def load_artifacts():
    required_paths = {
        "XGBoost classifier": MODEL_PATH,
        "Label encoder": LABEL_ENCODER_PATH,
        "BERT model directory": BERT_DIR,
        "Tokenizer directory": TOKENIZER_DIR,
    }
    missing = [
        name for name, path in required_paths.items()
        if not os.path.exists(path)
    ]
    if missing:
        raise FileNotFoundError(
            "The following trained artifact(s) could not be found: "
            + ", ".join(missing)
            + ". Ensure that all model files and folders are in the "
              "same project directory as mentalhealth.py."
        )
    classifier = joblib.load(MODEL_PATH)
    label_encoder = joblib.load(LABEL_ENCODER_PATH)
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER_DIR,
        local_files_only=True
    )
    bert_model = AutoModel.from_pretrained(
        BERT_DIR,
        local_files_only=True
    )
    # The notebook used CPU for BERT embedding generation.
    device = torch.device("cpu")
    bert_model.to(device)
    bert_model.eval()

    return classifier, label_encoder, tokenizer, bert_model, device
# 3. LOAD THE SAME SPACY PIPELINE USED DURING TRAINING

@st.cache_resource
def load_spacy_model():
    return spacy.load("en_core_web_lg")

# 4. TEXT PREPROCESSING

def preprocess_text(text, nlp):
    text = str(text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    doc = nlp(text.lower())
    tokens = []
    for token in doc:
        if token.is_stop:
            continue
        if not token.is_alpha:
            continue
        tokens.append(token.lemma_)
    return " ".join(tokens)
# 5. GENERATE DISTILBERT CLS EMBEDDINGS

def generate_bert_embedding(
    cleaned_text,
    tokenizer,
    bert_model,
    device
):
    encoding = tokenizer(
        [cleaned_text],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=32
    )
    encoding = {
        key: value.to(device)
        for key, value in encoding.items()
    }
    with torch.no_grad():
        outputs = bert_model(**encoding)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
    return cls_embedding.cpu().numpy()

# 6. APPLICATION INTERFACE
st.title("Mental Health Status Detection System")
st.write(
    "This application uses a pretrained DistilBERT model to generate "
    "text embeddings and an XGBoost classifier to predict the mental "
    "health status category represented in the training data."
)
st.sidebar.title("About the System")
st.sidebar.write(
    "The system uses NLP preprocessing, DistilBERT embeddings, "
    "and a previously trained XGBoost classification model."
)
try:
    with st.spinner("Loading trained models and NLP components..."):
        classifier, label_encoder, tokenizer, bert_model, device = (
            load_artifacts()
        )
        nlp = load_spacy_model()
    st.sidebar.success("Models loaded successfully")
except Exception as error:
    st.error("The application could not load its trained artifacts.")
    st.code(str(error))
    st.info(
        "Check that the model files and folders are included in your "
        "GitHub repository and that requirements.txt installs the "
        "required Python packages and spaCy language model."
    )
    st.stop()
# Display the classes saved by the notebook's LabelEncoder.
classes = label_encoder.classes_
st.sidebar.subheader("Prediction Categories")
for category in classes:
    st.sidebar.write(f"• {category}")
# ============================================================
st.divider()
st.subheader("Enter a Statement")
user_text = st.text_area(
    "Describe how you have been feeling",
    placeholder="Enter your statement here...",
    height=180
)
if st.button("Predict Mental Health Status", type="primary"):
    if not user_text.strip():
        st.warning("Please enter a statement before making a prediction.")
    else:
        try:
            with st.spinner("Processing text and generating prediction..."):
                cleaned_text = preprocess_text(user_text, nlp)
                if not cleaned_text.strip():
                    st.warning(
                        "The statement did not contain usable words after "
                        "preprocessing. Please enter a more descriptive statement."
                    )
                    st.stop()
                embedding = generate_bert_embedding(
                    cleaned_text,
                    tokenizer,
                    bert_model,
                    device
                )
                predicted_encoded = classifier.predict(embedding)
                predicted_label = label_encoder.inverse_transform(
                    np.asarray(predicted_encoded, dtype=int)
                )[0]
                st.subheader("Prediction Result")
                st.success(f"Predicted category: **{predicted_label}**")
                # XGBoost was trained as a multiclass classifier.
                # These are model scores, not clinical probabilities.
                if hasattr(classifier, "predict_proba"):
                    scores = classifier.predict_proba(embedding)[0]
                    score_df = pd.DataFrame({
                        "Mental health category": classes,
                        "Model score": scores
                    }).sort_values(
                        "Model score",
                        ascending=False
                    )
                    st.subheader("Class Scores")
                    st.caption(
                        "These are model-generated class scores, not "
                        "clinical probabilities or diagnostic certainty."
                    )
                    display_df = score_df.copy()
                    display_df["Model score"] = display_df[
                        "Model score"
                    ].map(lambda value: f"{value * 100:.2f}%")

                    st.dataframe(
                        display_df,
                        hide_index=True,
                        use_container_width=True
                    )
                    st.bar_chart(
                        score_df.set_index(
                            "Mental health category"
                        )["Model score"]
                    )
        except Exception as error:
            st.error("An error occurred while generating the prediction.")
            st.code(str(error))

# 8. IMPORTANT INFORMATION
st.divider()
st.subheader("Important Information")
st.info(
    "This application is an experimental machine-learning text "
    "classification system for educational and research purposes. "
    "It does not provide a clinical diagnosis and must not be used "
    "to make treatment or emergency-risk decisions."
)
st.warning(
    "If you or someone else may be in immediate danger or at risk "
    "of self-harm, contact local emergency services or a qualified "
    "mental health professional. Do not rely on this application "
    "to assess immediate risk."
)
