# FAQ Chatbot

A simple FAQ chatbot built with Python, NLTK and scikit-learn. It matches a user's question to the most similar FAQ and replies with the stored answer.

## How it works

1. **Collect FAQs:** questions and answers are stored in `faqs.json`.
2. **Preprocess text (NLTK):** lowercase, remove punctuation, tokenize, remove stopwords, lemmatize.
3. **Vectorize:** FAQ questions are converted to TF-IDF vectors.
4. **Match:** the user's question is compared with every FAQ using cosine similarity.
5. **Respond:** the answer of the best match is shown. If the similarity is below the threshold (0.25), a fallback message is shown.

## Project files

| File | Purpose |
|------|---------|
| `chatbot.py` | Main chatbot logic and command-line chat |
| `app.py` | Optional chat UI built with Streamlit |
| `faqs.json` | FAQ dataset |
| `requirements.txt` | Python dependencies |

## How to run

```
pip install -r requirements.txt
python chatbot.py
```

For the chat UI:

```
streamlit run app.py
```

## Example

```
You: how can I track my order
Bot: Go to 'My Orders' in your account and click 'Track Order'. You will also receive a tracking link by email once your order ships.
```

## Technologies

Python, NLTK, scikit-learn, Streamlit

## Future improvements

- Add more FAQs and paraphrases
- Use sentence embeddings (sentence-transformers) for better matching
- Log unanswered questions to improve the FAQ list
- 
