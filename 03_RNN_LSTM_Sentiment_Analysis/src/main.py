"""
RNN / LSTM SENTIMENT ANALYSIS PROJECT

What this code does:
1. Creates sample student feedback data
2. Converts text into numbers
3. Builds LSTM model using TensorFlow/Keras
4. Trains sentiment model
5. Predicts feedback as Positive or Negative
"""

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np


texts = [
    "class was excellent",
    "teacher explained well",
    "app is very useful",
    "course is good",
    "mentor helped me",
    "class was boring",
    "teacher did not explain",
    "app is very slow",
    "course is bad",
    "mentor did not help"
]

labels = [
    1, 1, 1, 1, 1,
    0, 0, 0, 0, 0
]

tokenizer = Tokenizer(num_words=100)
tokenizer.fit_on_texts(texts)

sequences = tokenizer.texts_to_sequences(texts)

X = pad_sequences(sequences, maxlen=5)
y = np.array(labels)

model = Sequential()

model.add(Embedding(input_dim=100, output_dim=16, input_length=5))
model.add(LSTM(32))
model.add(Dense(1, activation="sigmoid"))

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.fit(X, y, epochs=20, batch_size=2, verbose=1)

test_text = ["teacher is good"]

test_sequence = tokenizer.texts_to_sequences(test_text)
test_data = pad_sequences(test_sequence, maxlen=5)

prediction = model.predict(test_data)

if prediction[0][0] > 0.5:
    print("Sentiment: Positive")
else:
    print("Sentiment: Negative")