import streamlit as st
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from textblob import TextBlob

device = torch.device("cpu")
# Load Sentiment Model
sentiment_tokenizer = AutoTokenizer.from_pretrained("cardiffnlp/twitter-roberta-base-sentiment")
sentiment_model = AutoModelForSequenceClassification.from_pretrained("cardiffnlp/twitter-roberta-base-sentiment")

# Load Emotion Model
emotion_tokenizer = AutoTokenizer.from_pretrained("j-hartmann/emotion-english-distilroberta-base")
emotion_model = AutoModelForSequenceClassification.from_pretrained("j-hartmann/emotion-english-distilroberta-base")

# Emotion labels
emotion_labels = ['admiration','amusement','anger','annoyance','approval','caring','confusion','curiosity',
                  'desire','disappointment','disapproval','disgust','embarrassment','excitement','fear','gratitude',
                  'grief','joy','love','nervousness','optimism','pride','realization','relief','remorse','sadness',
                  'surprise','neutral']

# Functions
def get_sentiment(text):
    inputs = sentiment_tokenizer(text, return_tensors="pt", truncation=True).to(device)
    with torch.no_grad():
        logits = sentiment_model(**inputs).logits
    probs = torch.nn.functional.softmax(logits, dim=1)
    labels = ["Negative", "Neutral", "Positive"]
    return labels[torch.argmax(probs)]

def get_emotion(text):
    inputs = emotion_tokenizer(text, return_tensors="pt", truncation=True).to(device)
    with torch.no_grad():
        logits = emotion_model(**inputs).logits
    probs = torch.nn.functional.softmax(logits, dim=1)
    return emotion_labels[torch.argmax(probs)]


# Streamlit UI
st.title("🧠 AI-Powered Mental Health Chat Analyzer")
user_input = st.text_area("📝 Enter your journal or chat text here:")

if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        sentiment = get_sentiment(user_input)
        emotion = get_emotion(user_input)

        st.subheader("📊 Results:")
        st.write(f"**Sentiment:** {sentiment}")
        st.write(f"**Detected Emotion:** {emotion}")

        st.subheader("🧘 Feedback:")
        if sentiment == "Negative":
            st.info("Your text seems a bit down. Try writing about something that made you feel grateful today.")
        elif sentiment == "Positive":
            st.success("Great! Keep expressing your positive energy.")
        else:
            st.write("Your tone seems neutral. Feel free to dive deeper into your feelings.")
