import re
import streamlit as st
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

model = joblib.load("model.pkl")
tfidf = joblib.load("vectorizer.pkl")


def clean_text(text):
    text = text.lower()
    res = ""
    for ch in text :
        if ch.isalpha() or ch == " ":
            res += ch
    return res


stop_words = set(stopwords.words("english"))
def remove_stop_words(text):
    words = text.split()
    res = ""
    for word in words:
        if word not in stop_words:
            res += word + " "
    return res.strip()

def stem_text(text):
    stemmer = PorterStemmer()
    words = text.split()
    res = ""
    for word in words:
        res += stemmer.stem(word) + " "
    return res.strip()


st.set_page_config(
    page_title="SMS Spam Detector",
    layout="centered"
)

st.title("SMS Spam Detector")

st.write("Enter an SMS message to check whether it is Spam or Ham.")

message = st.text_area(
    "Enter your message:",
    placeholder="Enter your message here...",
    height=150
)

if st.button("🔍 Check Message"):

    if message.strip() == "":
        st.warning("Please enter a message.")

    else:

        # Step 1: Clean text
        cleaned_text = clean_text(message)

        # Step 2: Remove stop words
        cleaned_text = remove_stop_words(cleaned_text)

        # Step 3: Stemming
        cleaned_text = stem_text(cleaned_text)

        # Step 4: TF-IDF transformation
        message_vector = tfidf.transform([cleaned_text])

        # Step 5: Prediction
        prediction = model.predict(message_vector)[0]

        # Step 6: Display result
        if prediction == 1:
            st.error("🚨 SPAM")
            st.write("This message is predicted as Spam.")

        else:
            st.success("✅ NOT SPAM")
            st.write("This message is predicted as Not Spam.")

        # Show processed text
        # st.subheader("Processed Message")
        # st.write(cleaned_text)

