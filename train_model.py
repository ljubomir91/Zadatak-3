import pandas as pd
import numpy as np
import pickle
from collections import Counter

# Učitavanje i čišćenje podataka
df = pd.read_csv('products.csv')
df.columns = df.columns.str.strip()
df = df.dropna(subset=['Product Title', 'Category Label'])
df['Category Label'] = df['Category Label'].str.strip().str.lower()
replace_map = {'fridge': 'fridges', 'mobile phone': 'mobile phones', 'cpu': 'cpus'}
df['Category Label'] = df['Category Label'].replace(replace_map)

# Mapiranje kategorija
categories = sorted(df['Category Label'].unique())
num_classes = len(categories)
label_to_id = {label: i for i, label in enumerate(categories)}
df['label_id'] = df['Category Label'].map(label_to_id)

# Train/test split (manualno, bez sklearn)
np.random.seed(42)
indices = np.arange(len(df))
np.random.shuffle(indices)
split = int(0.8 * len(df))
train_idx = indices[:split]
test_idx = indices[split:]
train_df = df.iloc[train_idx]
test_df = df.iloc[test_idx]

# Građenje vokabulara na train skupu
vocab = set()
for title in train_df['Product Title']:
    words = title.lower().split()
    vocab.update(words)
vocab = sorted(vocab)
word_to_id = {word: i for i, word in enumerate(vocab)}
V = len(vocab)

# Brojanje za Naive Bayes
class_counts = np.zeros(num_classes)
word_counts = np.zeros((num_classes, V))
for _, row in train_df.iterrows():
    label = row['label_id']
    class_counts[label] += 1
    words = row['Product Title'].lower().split()
    word_counter = Counter(words)
    for word, count in word_counter.items():
        if word in word_to_id:
            word_counts[label, word_to_id[word]] += count

# Prior verovatnoće
priors = np.log(class_counts / len(train_df))

# Uslovne verovatnoće sa Laplace smoothing
alpha = 1.0
cond_probs = np.log((word_counts + alpha) / (word_counts.sum(axis=1)[:, np.newaxis] + alpha * V))

# Čuvanje modela
model_data = {
    'categories': categories,
    'priors': priors,
    'cond_probs': cond_probs,
    'vocab': vocab,
    'word_to_id': word_to_id
}
with open('model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

# Evaluacija na test skupu
correct = 0
for _, row in test_df.iterrows():
    true_label = row['label_id']
    words = row['Product Title'].lower().split()
    word_counter = Counter(words)
    scores = priors.copy()
    for word, count in word_counter.items():
        if word in word_to_id:
            wid = word_to_id[word]
            scores += count * cond_probs[:, wid]
    pred_id = np.argmax(scores)
    if pred_id == true_label:
        correct += 1
accuracy = correct / len(test_df)
print(f'Tačnost na test skupu: {accuracy:.4f}')
print('Model sačuvan u model.pkl')