import pdfplumber
import re
import os
import unicodedata

import arabic_reshaper
from bidi.algorithm import get_display

from sklearn.feature_extraction.text import TfidfVectorizer


# -------------------------------
# Simple Tokenizer
# -------------------------------
def simple_word_tokenize(text):
    return text.split()


# -------------------------------
# Arabic Stopwords (IMPROVED)
# -------------------------------
arabic_stopwords = set([
    "في", "من", "على", "إلى", "عن", "مع",
    "هذا", "هذه", "هو", "هي", "كما",
    "أن", "إن", "كان", "كانت",
    "ذلك", "هناك", "ما", "ماذا",
    "لم", "لن", "له", "لها",
    "كل", "قد", "و", "أو", "ثم",
    "به", "بها",

    "الى", "فى", "فيه", "فيها",
    "علي", "عليه", "عليها",
    "وفي", "وفيه", "وفيها",
    "اي", "ايضا",
    "مثل"
])


# -------------------------------
# Display Arabic correctly
# -------------------------------
def display_arabic(text):
    reshaped = arabic_reshaper.reshape(text)
    return get_display(reshaped)


# -------------------------------
# Fix reversed Arabic (PDF)
# -------------------------------
def fix_arabic_text(text):
    fixed_lines = []

    for line in text.split("\n"):
        words = line.split()
        words = words[::-1]
        words = [w[::-1] for w in words]
        fixed_lines.append(" ".join(words))

    return "\n".join(fixed_lines)


# -------------------------------
# Normalize Arabic
# -------------------------------
def normalize_arabic(text):
    text = unicodedata.normalize('NFKC', text)

    text = re.sub("[إأآا]", "ا", text)
    text = re.sub("ى", "ي", text)
    text = re.sub("ؤ", "و", text)
    text = re.sub("ئ", "ي", text)
    text = re.sub("ة", "ه", text)

    return text


# -------------------------------
# Clean word (SAFE)
# -------------------------------
def clean_word(word):
    word = normalize_arabic(word)

    # remove "و"
    if word.startswith("و") and len(word) > 3:
        word = word[1:]

    # remove "ال"
    if word.startswith("ال") and len(word) > 3:
        word = word[2:]

    return word


# -------------------------------
# Extract text from PDF
# -------------------------------
def extract_text_from_pdf(pdf_path):
    documents = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                documents.append(text)

    return documents


# -------------------------------
# Clean + Tokenize (FINAL VERSION)
# -------------------------------
def preprocess_arabic(text):
    text = normalize_arabic(text)

    # remove punctuation
    text = re.sub(r'[^\u0600-\u06FF\s]', ' ', text)

    # normalize spaces
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = simple_word_tokenize(text)

    cleaned_tokens = []

    for w in tokens:
        if len(w) < 2:
            continue

        w = clean_word(w)

        # remove stopwords + noise
        if (
            w not in arabic_stopwords
            and len(w) > 2
            and not (w.startswith("ا") and len(w) <= 3)
        ):
            cleaned_tokens.append(w)

    return cleaned_tokens


# -------------------------------
# MAIN
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
pdf_path = os.path.join(BASE_DIR, "Document.pdf")

documents = extract_text_from_pdf(pdf_path)

print(f"\nTotal pages extracted: {len(documents)}")

processed_docs = []


# -------------------------------
# SHOW TEXT + TOKENS
# -------------------------------
for i, doc in enumerate(documents):

    print("\n" + "="*60)
    print(display_arabic(f"📄 Page {i+1} - TEXT:\n"))

    fixed_text = fix_arabic_text(doc)
    fixed_text = normalize_arabic(fixed_text)

    print(display_arabic(fixed_text))

    tokens = preprocess_arabic(fixed_text)

    print(display_arabic(f"\n📄 Page {i+1} - TOKENS:\n"))
    print([display_arabic(t) for t in tokens])

    processed_docs.append(" ".join(tokens))


# -------------------------------
# TF-IDF
# -------------------------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(processed_docs)
features = vectorizer.get_feature_names_out()


# -------------------------------
# ALL TF-IDF
# -------------------------------
for i, doc_vector in enumerate(X.toarray()):

    print("\n" + "-"*60)
    print(display_arabic(f"📄 Page {i+1} - TF-IDF:\n"))

    for word, score in zip(features, doc_vector):
        if score > 0:
            print(f"{display_arabic(word)}: {score:.4f}")


# -------------------------------
# TOP 5 KEYWORDS
# -------------------------------
for i, doc_vector in enumerate(X.toarray()):

    print("\n" + "*"*60)
    print(display_arabic(f"📄 Page {i+1} - TOP 5:\n"))

    sorted_indices = doc_vector.argsort()[::-1]

    for idx in sorted_indices[:5]:
        print(f"{display_arabic(features[idx])}: {doc_vector[idx]:.4f}")