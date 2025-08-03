# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
import re

# NOTE: The custom tokenizer has been removed for performance.
# We will now use the vectorizer's built-in capabilities.

def plot_confusion_matrix(cm, classes, normalize=False, title='Confusion matrix', cmap=plt.cm.Blues):
    """
    This function prints and plots the confusion matrix.
    """
    plt.imshow(cm, interpolation='nearest', cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        print("Normalized confusion matrix")
    else:
        print('Confusion matrix, without normalization')

    thresh = cm.max() / 2.
    for i, j in ((i, j) for i in range(cm.shape[0]) for j in range(cm.shape[1])):
        plt.text(j, i, f"{cm[i, j]:.2f}" if normalize else f"{cm[i, j]}",
                 horizontalalignment="center",
                 color="black")

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.show()

def main():
    """
    Main function to run the fake news detection process with the new dataset.
    """
    # --- Data Loading (Using the new WELFake dataset) ---
    try:
        df = pd.read_csv('WELFake_Dataset.csv', engine='python', on_bad_lines='skip')
        print("WELFake_Dataset.csv loaded successfully.")
    except FileNotFoundError:
        print("Could not find 'WELFake_Dataset.csv'. Please download it from Kaggle and place it in the project folder.")
        return

    # --- Data Cleaning and Preparation ---
    df.dropna(subset=['text', 'label'], inplace=True)
    df['label'] = pd.to_numeric(df['label'], errors='coerce')
    df.dropna(subset=['label'], inplace=True)
    df = df[df['label'].isin([0, 1])]
    df['label'] = df['label'].astype(int)

    # --- Use a larger sample of the data for better accuracy ---
    print(f"Original dataset size: {len(df)} articles.")
    sample_size = 40000 
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=42)
        print(f"Using a larger sample of {len(df)} articles for better accuracy.")

    if df.empty:
        print("Error: The dataframe is empty after cleaning. Please check the 'WELFake_Dataset.csv' file.")
        return

    df['content'] = df['title'].fillna('') + ' ' + df['text']
    
    print("Data loaded and combined.")
    X = df['content']
    y = df['label']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # --- Feature Extraction (FASTER METHOD) ---
    print("\nStarting feature extraction with TfidfVectorizer...")
    # REMOVED the custom tokenizer for a massive speed improvement.
    # The vectorizer will handle tokenizing internally.
    tfidf_vectorizer = TfidfVectorizer(
        stop_words='english',
        lowercase=True,
        max_features=2000,
        ngram_range=(1,2)
    )
    X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
    X_test_tfidf = tfidf_vectorizer.transform(X_test)
    print("Feature extraction complete.")

    # --- Model Training ---
    print("\nTraining the new model...")
    pac = PassiveAggressiveClassifier(max_iter=100, random_state=42)
    pac.fit(X_train_tfidf, y_train)
    print("Model training complete.")

    # --- Model Evaluation ---
    print("\nEvaluating the new model...")
    y_pred = pac.predict(X_test_tfidf)
    score = accuracy_score(y_test, y_pred)
    print(f'Accuracy: {round(score*100, 2)}%')
    cm = confusion_matrix(y_test, y_pred)
    plot_confusion_matrix(cm, classes=['Fake', 'Real'])

    # --- Save the NEW, SMALLER model and vectorizer ---
    print("\nSaving new, smaller model and vectorizer to disk...")
    with open('model.pkl', 'wb') as model_file:
        pickle.dump(pac, model_file)
    with open('vectorizer.pkl', 'wb') as vectorizer_file:
        pickle.dump(tfidf_vectorizer, vectorizer_file)
    print("New model and vectorizer saved as 'model.pkl' and 'vectorizer.pkl'")
    print("\nTraining complete. You can now upload the project to GitHub.")


if __name__ == '__main__':
    main()