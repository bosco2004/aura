import nltk
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lsa import LsaSummarizer
from textblob import TextBlob
import spacy

# Ensure the necessary NLTK resource is available.
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Load spaCy model (ensure you have downloaded it via: python -m spacy download en_core_web_sm)
try:
    nlp = spacy.load("en_core_web_sm")
except Exception as e:
    raise Exception("spaCy model 'en_core_web_sm' is not installed. Run 'python -m spacy download en_core_web_sm'.")

class ContextAnalyzer:
    def __init__(self):
        import nltk
        from textblob import TextBlob
        import spacy
        nltk.data.path.append('/Users/mbosch/nltk_data')
        self.spacy_nlp = spacy.load("en_core_web_sm")
        print("ContextAnalyzer loaded from filtering_module/context_analysis.py")

    def summarize_text(self, text, num_sentences=3):
        """
        Extracts the first few sentences from the input as a simple extractive summary.
        """
        import re
        sentences = re.split(r'(?<=[.!?]) +', text.strip())
        return " ".join(sentences[:num_sentences]) if sentences else "No summary"

    def extract_key_phrases(self, text):
        doc = self.spacy_nlp(text)
        return [chunk.text for chunk in doc.noun_chunks if len(chunk.text.strip()) > 1]

    def analyze_sentiment(self, text):
        from textblob import TextBlob
        blob = TextBlob(text)
        return {
            "polarity": blob.sentiment.polarity,
            "subjectivity": blob.sentiment.subjectivity
        }


if __name__ == "__main__":
    analyzer = ContextAnalyzer()
    test_text = ("I need help understanding my loan terms. "
                 "This car has great mileage, but I don’t know much about its engine. "
                 "Can you tell me the interest rate on this model?")
    print("Summary:", analyzer.summarize_text(test_text, num_sentences=3))
    print("Key Phrases:", analyzer.extract_key_phrases(test_text))
    print("Sentiment:", analyzer.analyze_sentiment(test_text))