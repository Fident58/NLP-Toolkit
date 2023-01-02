import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import string

# Download necessary NLTK data (run once)
try:
    nltk.data.find(\'sentiment/vader_lexicon.zip\')
except nltk.downloader.DownloadError:
    nltk.download(\'vader_lexicon\')
try:
    nltk.data.find(\'corpora/stopwords.zip\')
except nltk.downloader.DownloadError:
    nltk.download(\'stopwords\')
try:
    nltk.data.find(\'tokenizers/punkt.zip\')
except nltk.downloader.DownloadError:
    nltk.download(\'punkt\')

# Initialize the VADER sentiment intensity analyzer
sia = SentimentIntensityAnalyzer()

# Load English stopwords
stop_words = set(stopwords.words(\'english\'))

def preprocess_text(text):
    """
    Preprocesses text by lowercasing, removing punctuation, and removing stopwords.
    """
    text = text.lower()
    text = \'\'.join([char for char in text if char not in string.punctuation])
    tokens = word_tokenize(text)
    filtered_tokens = [word for word in tokens if word not in stop_words]
    return \' \'.join(filtered_tokens)

def analyze_sentiment(text):
    """
    Analyzes the sentiment of a given text using VADER.
    Returns a dictionary with compound, positive, neutral, and negative scores.
    """
    preprocessed_text = preprocess_text(text)
    if not preprocessed_text.strip(): # Handle empty string after preprocessing
        return {\'neg\': 0.0, \'neu\': 0.0, \'pos\': 0.0, \'compound\': 0.0}
    
    scores = sia.polarity_scores(preprocessed_text)
    return scores

def classify_sentiment(text):
    """
    Classifies sentiment as positive, negative, or neutral based on the compound score.
    """
    scores = analyze_sentiment(text)
    compound_score = scores[\'compound\']
    if compound_score >= 0.05:
        return \'Positive\'
    elif compound_score <= -0.05:
        return \'Negative\'
    else:
        return \'Neutral\'

if __name__ == \'__main__\':
    # Example usage
    texts = [
        "This movie was absolutely fantastic! I loved every moment of it.",
        "The service was terrible, and the food was mediocre at best.",
        "It was an okay experience, nothing special.",
        "I am so happy today!",
        "I hate this product.",
        ""
    ]

    print("\n--- Sentiment Analysis Results ---")
    for i, text in enumerate(texts):
        print(f"\nText {i+1}: {text}")
        scores = analyze_sentiment(text)
        classification = classify_sentiment(text)
        print(f"  Scores: {scores}")
        print(f"  Classification: {classification}")

    # Another example with a longer text
    long_text = (
        "The new AI model released by the team shows promising results. "
        "However, there are still some challenges with its deployment in real-world scenarios. "
        "Overall, it\'s a significant step forward, but more research is needed to address its limitations."
    )
    print(f"\nText: {long_text}")
    scores = analyze_sentiment(long_text)
    classification = classify_sentiment(long_text)
    print(f"  Scores: {scores}")
    print(f"  Classification: {classification}")

    print("\nSentiment analysis complete.")
