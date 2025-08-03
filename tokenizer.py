import re
from nltk.stem.porter import PorterStemmer

# Initialize the Porter Stemmer
porter_stemmer = PorterStemmer()

def stemming_tokenizer(text):
    """
    A custom tokenizer that performs stemming.
    It is placed in its own file to be safely used by pickle.
    """
    # Remove non-alphabetic characters and split into tokens
    tokens = re.sub("[^a-zA-Z]", " ", text).split()
    # Stem each token
    stemmed_tokens = [porter_stemmer.stem(token) for token in tokens]
    # The vectorizer expects a list of tokens, not a single string
    return stemmed_tokens
