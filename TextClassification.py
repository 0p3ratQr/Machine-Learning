import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
import matplotlib.pyplot as plt


df = pd.read_csv('test.csv', header=None)
df.columns = ['label', 'title', 'description']
df = df[df['label'] != 'label'] 
df = df[df['label'].apply(lambda x: str(x).isdigit())]
df['label'] = df['label'].astype(int)


df = df.fillna({'title': '', 'description': ''})
df['text'] = df['title'] + ' ' + df['description']
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df['label'])

vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['text']).toarray()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\n Logistic Regression:")
logreg = LogisticRegression(max_iter=1000)
logreg.fit(X_train, y_train)
y_pred_logreg = logreg.predict(X_test)
print(classification_report(y_test, y_pred_logreg))

print("\n Neural Network (Keras):")
num_classes = len(np.unique(y_train))
y_train_cat = to_categorical(y_train, num_classes)
y_test_cat = to_categorical(y_test, num_classes)

model = Sequential()
model.add(Dense(512, activation='relu', input_shape=(X.shape[1],)))
model.add(Dropout(0.3))
model.add(Dense(256, activation='relu'))
model.add(Dropout(0.3))
model.add(Dense(num_classes, activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

history = model.fit(X_train, y_train_cat, epochs=10, batch_size=64, validation_split=0.2, verbose=1)

loss, accuracy = model.evaluate(X_test, y_test_cat)
print(f"\nТочность нейросети: {accuracy:.4f}")


print("\nСравнение точности моделей:")
print(f"Logistic Regression Accuracy: {accuracy_score(y_test, y_pred_logreg):.4f}")
print(f"Neural Network Accuracy: {accuracy:.4f}")

plt.plot(history.history['accuracy'], label='Train Acc')
plt.plot(history.history['val_accuracy'], label='Val Acc')
plt.title('Accuracy per Epoch')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()

print("\n Эксперименты:")

def run_experiment(sample_size=1000, use_title=True, use_description=True):
    print(f"\n Sample size: {sample_size} | Features: {'title' if use_title else ''} {'+ description' if use_description else ''}")
    sample_df = df.sample(sample_size, random_state=42)
    
    sample_df = sample_df.fillna({'title': '', 'description': ''})

    sample_df['text'] = ''
    if use_title:
        sample_df['text'] += sample_df['title']
    if use_description:
        if use_title: 
            sample_df['text'] += ' ' + sample_df['description']
        else:
            sample_df['text'] += sample_df['description']
    
    y_exp = label_encoder.transform(sample_df['label'])
    X_exp = vectorizer.fit_transform(sample_df['text']).toarray()
    X_train_exp, X_test_exp, y_train_exp, y_test_exp = train_test_split(X_exp, y_exp, test_size=0.2, random_state=42)
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_exp, y_train_exp)
    preds = model.predict(X_test_exp)
    acc = accuracy_score(y_test_exp, preds)
    print(f"Accuracy: {acc:.4f}")

run_experiment(sample_size=500)
run_experiment(sample_size=1000)
run_experiment(sample_size=2000)

run_experiment(sample_size=2000, use_title=True, use_description=False)

run_experiment(sample_size=2000, use_title=False, use_description=True)