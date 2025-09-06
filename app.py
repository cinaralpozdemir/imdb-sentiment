import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
import streamlit as st

# ------------------------------
# Force CPU
# ------------------------------
device = torch.device("cpu")


@st.cache_resource
def load_model():
    model_path = "./sentiment_model"

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Load config
    config = AutoConfig.from_pretrained(model_path)

    # Build model
    model = AutoModelForSequenceClassification.from_config(config)

    # Load weights
    state_dict = torch.load(f"{model_path}/pytorch_model.bin", map_location="cpu")
    model.load_state_dict(state_dict)

    # Move to CPU and eval mode
    model.to(device)
    model.eval()

    return tokenizer, model


# Call once, cache result
tokenizer, model = load_model()


# ------------------------------
# Prediction function
# ------------------------------
def predict_sentiment(text: str):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)

    label = torch.argmax(probs, dim=1).item()
    return "Positive" if label == 1 else "Negative", probs[0].tolist()


# ------------------------------
# Streamlit UI
# ------------------------------
st.title("🎬 Sentiment Analysis App")
st.write("Type a movie review and get sentiment prediction:")

user_input = st.text_area("Enter a review:")

if st.button("Classify"):
    label, probs = predict_sentiment(user_input)
    st.write(f"**Prediction:** {label}")
    st.write(f"Confidence: Negative={probs[0]:.2f}, Positive={probs[1]:.2f}")
