import pickle
import numpy as np
from collections import Counter

# Učitavanje modela
with open('model.pkl', 'rb') as f:
    model_data = pickle.load(f)

categories = model_data['categories']
priors = model_data['priors']
cond_probs = model_data['cond_probs']
word_to_id = model_data['word_to_id']

# Funkcija za predikciju
def predict_category(title):
    words = title.lower().split()
    word_counter = Counter(words)
    scores = priors.copy()
    for word, count in word_counter.items():
        if word in word_to_id:
            wid = word_to_id[word]
            scores += count * cond_probs[:, wid]
    pred_id = np.argmax(scores)
    return categories[pred_id]

# Interaktivni unos
print("Unesite naziv proizvoda za predikciju kategorije (ili 'exit' za kraj):")
while True:
    user_input = input("> ")
    if user_input.lower() == 'exit':
        break
    predicted = predict_category(user_input)
    print(f"Predviđena kategorija: {predicted}")