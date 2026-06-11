import pandas as pd
import requests
import io
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

print("1. Mengunduh dataset SMS Spam langsung dari online repository...")# Mengambil dataset SMS Spam yang populer di UCL Machine Learning Repository
url = "https://raw.githubusercontent.com/justmarkham/DAT8/master/data/sms.tsv"
response = requests.get(url) 


df = pd.read_csv(io.StringIO(response.text), sep='\t', header=None, names=['label', 'message'])# Membaca data berformat TSV (Tab Separated Values)
print(f"   [Sukses] Berhasil memuat {df.shape[0]} data SMS.")


df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})# konvert ham dan spam jadi 0/1

X = df['message']
y = df['label_num']

print("2. Membagi data menjadi 80% Training dan 20% Testing...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("3. Mengubah teks SMS menjadi matriks angka (Fitur Ekstraksi)...")# Menggunakan CountVectorizer untuk menghitung kemunculan kata di setiap SMS
vect = CountVectorizer()
X_train_dtm = vect.fit_transform(X_train)
X_test_dtm = vect.transform(X_test)

print("4. Melatih model Multinomial Naive Bayes...")
nb = MultinomialNB()
nb.fit(X_train_dtm, y_train)

print("5. Menguji performa model...")
y_pred_class = nb.predict(X_test_dtm)

# Evaluasi
akurasi = accuracy_score(y_test, y_pred_class)
print("\n" + "="*50)
print("             HASIL EVALUASI MODEL SPAM             ")
print("="*50)
print(f"Akurasi Deteksi: {akurasi * 100:.2f}%\n")
print("Laporan Klasifikasi Detail:")
print(classification_report(y_test, y_pred_class, target_names=['Bukan Spam (Ham)', 'Spam']))
print("="*50)

# disini saya memulai uji coba secara real time
print("\n[Uji Coba Mandiri] Mengetes 2 SMS baru:")
sms_baru = [
    "Hey, are you free tonight? Let's grab some coffee after class.",
    "URGENT! You have won a 1,000 cash prize! Claim your reward now by calling 0812345"
]


sms_baru_dtm = vect.transform(sms_baru) # untuk tranformasi dari huruf ke angka
prediksi_baru = nb.predict(sms_baru_dtm)

for sms, pred in zip(sms_baru, prediksi_baru):
    status = "SPAM " if pred == 1 else "AMAN "
    print(f"-> SMS: '{sms}' \n   Hasil Prediksi: {status}\n")