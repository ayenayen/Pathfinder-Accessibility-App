import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

nama_file = "dataset_isyarat.csv"
print("[*] Membaca dataset...")

data = pd.read_csv(nama_file, header=None)

X = data.iloc[:, :-1].values
y = data.iloc[:, -1].values

print(f"[*] Total data: {len(X)} sampel dari {len(np.unique(y))} gesture berbeda.")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
akurasi = accuracy_score(y_test, y_pred)
print(f"[*] Akurasi Model AI Anda: {akurasi * 100:.2f}%")

nama_model = "model_isyarat.pkl"
with open(nama_model, 'wb') as f:
    pickle.dump(model, f)
    
print(f"[*] Berhasil menyimpan model kecerdasan buatan sebagai '{nama_model}'")
