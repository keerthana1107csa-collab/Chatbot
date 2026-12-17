"""
FAQ Chatbot
-----------
Pipeline:
  1. Load FAQs (question + answer) from faqs.json
  2. Preprocess text with NLTK (lowercase, remove punctuation, tokenize,
     remove stopwords, lemmatize)
  3. Convert FAQ questions to TF-IDF vectors
  4. For each user query, compute cosine similarity against all FAQs
  5. Return the answer of the best match (or a fallback if similarity is low)
"""
import json
import re
from pathlib import Path

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---- One-time download of NLTK resources ----
for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

GREETINGS = {"hi", "hello", "hey", "good morning", "good evening"}
EXITS = {"quit", "exit", "bye", "goodbye"}


def preprocess(text: str) -> str:
    """Clean and normalize text for matching."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in STOP_WORDS]
    tokens = [LEMMATIZER.lemmatize(t) for t in tokens]
    return " ".join(tokens)


class FAQChatbot:
    def __init__(self, faq_path="faqs.json", threshold=0.25):
        path = Path(faq_path)
        if not path.is_absolute():
            path = Path(__file__).parent / path
        with open(path, encoding="utf-8") as f:
            self.faqs = json.load(f)

        self.threshold = threshold
        self.questions = [faq["question"] for faq in self.faqs]
        self.clean_questions = [preprocess(q) for q in self.questions]

        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        self.faq_vectors = self.vectorizer.fit_transform(self.clean_questions)

    def get_response(self, user_input: str):
        """Return (answer, matched_question, score)."""
        text = user_input.strip().lower()

        if text in GREETINGS:
            return "Hello! Ask me anything about orders, shipping, returns or payments.", None, 1.0

        clean = preprocess(user_input)
        if not clean:
            return "Could you please rephrase your question?", None, 0.0

        user_vec = self.vectorizer.transform([clean])
        scores = cosine_similarity(user_vec, self.faq_vectors)[0]
        best_idx = scores.argmax()
        best_score = float(scores[best_idx])

        if best_score < self.threshold:
            return ("Sorry, I couldn't find an answer to that. "
                    "Try rephrasing, or contact support@example.com."), None, best_score

        return self.faqs[best_idx]["answer"], self.questions[best_idx], best_score

    def top_matches(self, user_input: str, k=3):
        """Useful for debugging / showing 'did you mean' suggestions."""
        user_vec = self.vectorizer.transform([preprocess(user_input)])
        scores = cosine_similarity(user_vec, self.faq_vectors)[0]
        order = scores.argsort()[::-1][:k]
        return [(self.questions[i], float(scores[i])) for i in order]


def main():
    bot = FAQChatbot()
    print("FAQ Chatbot ready! Type 'quit' to exit.\n")
    while True:
        user = input("You: ").strip()
        if not user:
            continue
        if user.lower() in EXITS:
            print("Bot: Goodbye! Have a great day.")
            break
        answer, matched, score = bot.get_response(user)
        print(f"Bot: {answer}")
        if matched:
            print(f"     (matched: '{matched}' | similarity: {score:.2f})")
        print()


if __name__ == "__main__":
    main()
