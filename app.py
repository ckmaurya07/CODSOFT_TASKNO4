from pathlib import Path

import joblib
import streamlit as st

from spam_classifier import classify_message


st.set_page_config(
    page_title="Spam or Not Spam",
    page_icon="sms",
    layout="centered",
)

st.title("Spam or Not Spam")
st.write("SMS message check karein")


@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "spam_model.joblib"
    return joblib.load(model_path)


message = st.text_area(
    "Message",
    placeholder="Apna SMS message yahan likhein...",
    height=150,
)

if st.button("Check Message", type="primary", use_container_width=True):
    if not message.strip():
        st.warning("Pehle message likhein.")
    else:
        model = load_model()
        label, spam_probability, signals = classify_message(model, message.strip())

        if label == "spam":
            st.error(f"SPAM ({spam_probability:.1%} model confidence)")
            if signals:
                st.caption("Detected signals: " + ", ".join(signals))
        else:
            st.success(
                f"NOT SPAM ({(1 - spam_probability):.1%} confidence)"
            )
