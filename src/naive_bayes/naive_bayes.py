import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.naive_bayes import ComplementNB
from sklearn.metrics import classification_report, confusion_matrix

usetf_idf = False

def naive_bayes_model(data_path):
    df = pd.read_csv(data_path)

    X = df["processed_text"]
    y = df["label"]

    print(f"Total reviews: {len(df)}")
    print("Splitting data into train and test sets...")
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

    print("Training Naive Bayes...")
    # naive_bayes = MultinomialNB()
    naive_bayes = ComplementNB()
    naive_bayes.fit(X_train_vec, y_train)

    print("Predicting...")
    y_pred = naive_bayes.predict(X_test_vec)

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

    feature_names = np.array(vectorizer.get_feature_names_out())
    log_prob = naive_bayes.feature_log_prob_

    top_negative = feature_names[np.argsort(log_prob[0])[-20:]]
    top_positive = feature_names[np.argsort(log_prob[1])[-20:]]

    print("\nTop 20 NEGATIVE indicators:")
    print(top_negative)

    print("\nTop 20 POSITIVE indicators:")
    print(top_positive)


if __name__ == "__main__":
    # --- Dataset1

    print("\n\n\nRunning logistic regression on Dataset1 English lemmatized reviews...")
    naive_bayes_model("../logistic_regression/english_lemmatized_reviews.csv")

    # --- Dataset2

    print("\n\n\nRunning logistic regression on Dataset2 englosh lematized reviews...")
    naive_bayes_model("../new_data/english_lemmatized_reviews.csv")
