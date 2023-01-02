import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

def analyze(text):
    sia = SentimentIntensityAnalyzer()
    return sia.polarity_scores(text)

if __name__ == '__main__':
    print(analyze('GitHub is great!'))