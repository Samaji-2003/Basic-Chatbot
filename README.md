Basic Chatbot

A simple Python chatbot that classifies user intents from a JSON dataset using a small Keras model.

Features
- Intent classification from `intents.json`
- Bag-of-words preprocessing with NLTK
- Trains a small neural network when no saved model exists
- Interactive chat loop in the terminal

Requirements
- Python 3.9+
- `tensorflow`
- `nltk`
- `numpy`

Install dependencies:

```bash
pip install tensorflow nltk numpy
```

Usage
Run the chatbot:

```bash
python main.py
```

Type `quit` to exit the chat.

Files
- `main.py`: training, inference, and chat loop
- `intents.json`: training data with patterns and responses
- `data.pickle`: cached training data (generated)
- `model.keras`: saved model (generated)

Notes
- If `model.keras` does not exist, the model is trained and saved automatically.
- If `data.pickle` does not exist, training data is rebuilt from `intents.json`.

Customization
Edit `intents.json` to add new tags, patterns, or responses, then delete `data.pickle` and `model.keras` so the model retrains.
