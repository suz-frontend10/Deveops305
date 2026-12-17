"""Shared, deterministic preprocessing; no NLTK downloads required."""
import re
import unicodedata
from nltk.stem import PorterStemmer

STEMMER = PorterStemmer()

def normalize_text(text):
    return ' '.join(unicodedata.normalize('NFKC', str(text)).casefold().split())

def clean_text(text):
    text = normalize_text(text)
    text = re.sub(r'https?://\S+|www\.\S+', ' urltoken ', text)
    text = re.sub(r'[$£€₹]', ' moneytoken ', text)
    # Preserve digits: phone numbers, prizes and short codes carry spam signals.
    text = re.sub(r'[^\w\s]', ' ', text)
    return ' '.join(text.split())

def remove_stopwords(text):
    # Intentionally retain stop words and negations for short SMS messages.
    return text

def stem_text(text):
    return ' '.join(STEMMER.stem(word) for word in text.split())

def preprocess(text):
    return stem_text(remove_stopwords(clean_text(text)))
