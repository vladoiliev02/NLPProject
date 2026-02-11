import numpy as np
import pandas as pd

import re

from langdetect import detect

import contractions
import nltk
from nltk import word_tokenize, pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix

usetf_idf = True

def nltk_pos_to_wordnet(pos_tag):
    if pos_tag.startswith("J"):
        return wordnet.ADJ
    elif pos_tag.startswith("V"):
        return wordnet.VERB
    elif pos_tag.startswith("N"):
        return wordnet.NOUN
    elif pos_tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN

def remove_contractions(text):
    expanded_words = []
    for word in text.split():
        try:
            expanded_words.append(contractions.fix(word))
        except Exception:
            print(f"Error expanding contraction for word: {word}")
            expanded_words.append(word)
    return " ".join(expanded_words)

def lemmatize_text(text):
    if not isinstance(text, str):
        return ""
    
    lang = detect_language(text)
    if lang != "en":
        return ""
    
    text = re.sub(r"\s+", " ", text).strip()
    text = remove_contractions(text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    
    lemmatizer = WordNetLemmatizer()
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)
    lemmas = []

    for word, pos in tagged:
        wn_pos = nltk_pos_to_wordnet(pos)
        lemma = lemmatizer.lemmatize(word, wn_pos)
        if lemma.isalpha():
            lemmas.append(lemma.lower())

    return " ".join(lemmas)

def detect_language(text):
    try:
        return detect(text)
    except:
        return "unknown"


def svm_model(data_path):
    print("\n==============================")
    print(f"Running SVM on: {data_path}")
    print("==============================\n")

    df = pd.read_csv(data_path)
    
    X = df["processed_text"]
    y = df["label"]

    print(f"Total reviews: {len(df)}")
    print("Splitting data into train and test sets...\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    if usetf_idf:
        print("Vectorizing text using TF-IDF Vectorizer...")
        vectorizer = TfidfVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            stop_words="english"
        )
    else:
        print("Vectorizing text using Count Vectorizer...")
        vectorizer = CountVectorizer(
            max_features=50000,
            ngram_range=(1, 2),
            stop_words="english"
        )

    print("Vectorizing text...")
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec  = vectorizer.transform(X_test)

    print("Training SVM model...")
    clf = LinearSVC()
    clf.fit(X_train_vec, y_train)

    print("Predicting on test set...")
    y_pred = clf.predict(X_test_vec)

    print("\n=== Classification report ===")
    print(classification_report(y_test, y_pred, digits=4))

    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(
        cm,
        index=["Actual Negative (0)", "Actual Positive (1)"],
        columns=["Predicted Negative (0)", "Predicted Positive (1)"]
    )
    print("\n=== Confusion matrix ===")
    print(cm_df)

    # For SVM you can inspect coefficients too
    feature_names = np.array(vectorizer.get_feature_names_out())
    coefs = clf.coef_[0]

    top_positive_idx = np.argsort(coefs)[-20:]
    print("\nTop 20 POSITIVE indicators:")
    print(feature_names[top_positive_idx])

    top_negative_idx = np.argsort(coefs)[:20]
    print("\nTop 20 NEGATIVE indicators:")
    print(feature_names[top_negative_idx])

    print("\n=== Enter your own review for prediction ===")
    print("Type EXIT to stop.\n")

    while True:
        user_review = input("Enter review: ").strip()
        if user_review.lower() == "exit":
            break

        user_review = lemmatize_text(user_review)
        user_vec = vectorizer.transform([user_review])
        prediction = clf.predict(user_vec)[0]

        label = "Positive 😀" if prediction == 1 else "Negative 😞"
        
        print(f"\nPrediction: {label}")

if __name__ == "__main__":
    # --- Dataset1

    # print("\n\n\nRunning logistic regression on Dataset1 English lemmatized reviews...")
    # svm_model("../logistic_regression/english_lemmatized_reviews.csv")

    # --- Dataset2

    print("\n\n\nRunning logistic regression on Dataset2 englosh lematized reviews...")
    svm_model("../new_data/english_lemmatized_reviews.csv")