
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report)
import re
import warnings
warnings.filterwarnings('ignore')

# Set style untuk visualisasi
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*60)
print("SISTEM DETEKSI CYBERBULLYING DI MEDIA SOSIAL")
print("Algoritma: SVM & Naive Bayes")
print("="*60)

# ==================== DATA PREPARATION ====================
print("\n[1] MEMUAT DAN MEMPROSES DATA...")

# Dataset contoh (dalam praktik, gunakan dataset real dari CSV)
# Label: 0 = Normal, 1 = Cyberbullying
normal_comments = [
      'selamat pagi semuanya semoga harimu menyenangkan',
    'terima kasih atas bantuannya sangat membantu sekali',
    'videonya bagus banget dan informatif',
    'setuju dengan pendapat ini keren banget',
    'saya suka konten seperti ini sangat bermanfaat',
    'pembelajaran yang baik untuk kita semua',
    'terimakasih sudah berbagi informasi berguna',
    'senang bisa belajar hal baru dari video ini',
    'kontennya berkualitas dan mudah dipahami',
    'sangat menginspirasi saya untuk terus belajar',
    'ide yang cemerlang dan inovatif',
    'terus berkarya dan sukses selalu',
    'postingan ini sangat bermanfaat buat banyak orang',
    'semangat terus ya keren banget',
    'bagus sekali penjelasannya mudah dipahami',
    'saya mendukung kegiatan ini semoga lancar',
    'terimakasih banyak atas informasinya',
    'menarik banget bahasannya',
    'penjelasan yang singkat padat dan jelas',
    'inspiratif sekali postingannya',
    'saya jadi semangat belajar lagi',
    'terima kasih sudah memberikan tips yang berguna',
    'pemaparan yang jelas dan mudah dipahami',
    'konten seperti ini harus lebih banyak lagi',
    'saya suka gaya penyampaiannya yang santai',
    'bagus banget buat pemula seperti saya',
    'semoga makin sukses selalu',
    'kontennya keren banget teruskan semangatnya',
    'terima kasih ilmunya sangat bermanfaat',
    'saya jadi termotivasi setelah nonton ini'
]

cyber_comments = [
   'dasar bodoh gak punya otak',
    'muka kayak gitu berani tampil di depan kamera',
    'jelek banget bikin mual sumpah',
    'tolol banget sih kamu gak ngerti apa-apa',
    'mending kamu mati aja deh kasian banget',
    'sampah masyarakat gak ada guna hidupmu',
    'kamu itu bego banget gak pantes ngomong',
    'najis banget kelakuanmu jijik liatnya',
    'anjing lo norak banget gaya lo',
    'babi lo gak tau malu banget',
    'autis banget tingkahmu kayak orang gila',
    'goblok parah gak bisa mikir ya',
    'dasar miskin mental pengemis',
    'otak udang banget sih kamu',
    'kelakuan lo kayak bocah gak punya malu',
    'brengsek banget sumpah kesel liatnya',
    'lo norak banget gayamu kampungan parah',
    'malu-maluin aja tampil di medsos begini',
    'dasar jelek norak kampungan',
    'ngaca dulu sebelum ngomong bego',
    'lo pantes dihujat seluruh netizen',
    'kasian banget hidup lo gagal total',
    'gak pantes hidup di dunia nyata',
    'anjir muka lo kayak tembok retak',
    'mulut lo bau sampah ngomong asal',
    'otak lo kayak batu keras banget',
    'lo malu-maluin banget sumpah pengen muntah',
    'parah banget kelakuan lo norak abis',
    'mending lo minggat dari internet',
    'kasian keluarga lo punya anak kayak gini',
    'gak heran lo dijauhin semua orang',
]

# ==================== GABUNGKAN DATA ====================
texts = normal_comments + cyber_comments
labels = [0]*len(normal_comments) + [1]*len(cyber_comments)

df = pd.DataFrame({'text': texts, 'label': labels})
print(f"Total data: {len(df)} (Normal: {sum(df['label']==0)}, Cyberbullying: {sum(df['label']==1)})")

# Fungsi preprocessing text
def preprocess_text(text):
    """Membersihkan dan normalisasi text"""
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df['clean_text'] = df['text'].apply(preprocess_text)

# ==================== FEATURE EXTRACTION ====================
print("\n[2] EKSTRAKSI FITUR DENGAN TF-IDF...")

vectorizer = TfidfVectorizer(max_features=100, ngram_range=(1, 2))
X = vectorizer.fit_transform(df['clean_text'])
y = df['label']

print(f"Dimensi fitur: {X.shape}")
print(f"Jumlah vocabulary: {len(vectorizer.vocabulary_)}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"Data training: {X_train.shape[0]}")
print(f"Data testing: {X_test.shape[0]}")

# ==================== MODEL TRAINING ====================
print("\n[3] MELATIH MODEL...")

# Model SVM
print("\n   → Training SVM...")
svm_model = SVC(kernel='linear', C=1.0, random_state=42)
svm_model.fit(X_train, y_train)
svm_pred = svm_model.predict(X_test)

# Model Naive Bayes
print("   → Training Naive Bayes...")
nb_model = MultinomialNB(alpha=1.0)
nb_model.fit(X_train, y_train)
nb_pred = nb_model.predict(X_test)

# ==================== EVALUASI MODEL ====================
print("\n[4] EVALUASI PERFORMA MODEL...")

# Fungsi untuk menghitung metrik
def calculate_metrics(y_true, y_pred, model_name):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    
    print(f"\n{'='*50}")
    print(f"MODEL: {model_name}")
    print(f"{'='*50}")
    print(f"Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
    print(f"Precision : {prec:.4f} ({prec*100:.2f}%)")
    print(f"Recall    : {rec:.4f} ({rec*100:.2f}%)")
    print(f"F1-Score  : {f1:.4f} ({f1*100:.2f}%)")
    
    return {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'F1-Score': f1}

svm_metrics = calculate_metrics(y_test, svm_pred, "SVM (Support Vector Machine)")
nb_metrics = calculate_metrics(y_test, nb_pred, "Naive Bayes")

# ==================== CROSS VALIDATION ====================
print("\n[5] CROSS VALIDATION (5-Fold)...")

svm_cv = cross_val_score(svm_model, X, y, cv=5, scoring='accuracy')
nb_cv = cross_val_score(nb_model, X, y, cv=5, scoring='accuracy')

print(f"\nSVM CV Scores: {svm_cv}")
print(f"SVM Mean CV Accuracy: {svm_cv.mean():.4f} (±{svm_cv.std():.4f})")

print(f"\nNaive Bayes CV Scores: {nb_cv}")
print(f"Naive Bayes Mean CV Accuracy: {nb_cv.mean():.4f} (±{nb_cv.std():.4f})")

# ==================== CLASSIFICATION REPORT ====================
print("\n[6] LAPORAN KLASIFIKASI DETAIL...")

print("\nSVM Classification Report:")
print(classification_report(y_test, svm_pred, 
                          target_names=['Normal', 'Cyberbullying']))

print("\nNaive Bayes Classification Report:")
print(classification_report(y_test, nb_pred, 
                          target_names=['Normal', 'Cyberbullying']))

# ==================== VISUALISASI ====================
print("\n[7] MEMBUAT VISUALISASI...")

fig = plt.figure(figsize=(16, 10))

# 1. Perbandingan Metrik
ax1 = plt.subplot(2, 3, 1)
metrics_df = pd.DataFrame({
    'SVM': list(svm_metrics.values()),
    'Naive Bayes': list(nb_metrics.values())
}, index=list(svm_metrics.keys()))

metrics_df.plot(kind='bar', ax=ax1, width=0.7)
ax1.set_title('Perbandingan Metrik Performa Model', fontsize=12, fontweight='bold')
ax1.set_ylabel('Score')
ax1.set_ylim([0, 1.1])
ax1.legend(loc='lower right')
ax1.grid(True, alpha=0.3)
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

# 2. Confusion Matrix - SVM
ax2 = plt.subplot(2, 3, 2)
cm_svm = confusion_matrix(y_test, svm_pred)
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Blues', ax=ax2,
            xticklabels=['Normal', 'Cyberbullying'],
            yticklabels=['Normal', 'Cyberbullying'])
ax2.set_title('Confusion Matrix - SVM', fontsize=12, fontweight='bold')
ax2.set_ylabel('Actual')
ax2.set_xlabel('Predicted')

# 3. Confusion Matrix - Naive Bayes
ax3 = plt.subplot(2, 3, 3)
cm_nb = confusion_matrix(y_test, nb_pred)
sns.heatmap(cm_nb, annot=True, fmt='d', cmap='Greens', ax=ax3,
            xticklabels=['Normal', 'Cyberbullying'],
            yticklabels=['Normal', 'Cyberbullying'])
ax3.set_title('Confusion Matrix - Naive Bayes', fontsize=12, fontweight='bold')
ax3.set_ylabel('Actual')
ax3.set_xlabel('Predicted')

# 4. Cross Validation Comparison
ax4 = plt.subplot(2, 3, 4)
cv_data = pd.DataFrame({
    'SVM': svm_cv,
    'Naive Bayes': nb_cv
})
cv_data.plot(kind='box', ax=ax4)
ax4.set_title('Cross Validation Score Distribution', fontsize=12, fontweight='bold')
ax4.set_ylabel('Accuracy Score')
ax4.grid(True, alpha=0.3)

# 5. Distribusi Data
ax5 = plt.subplot(2, 3, 5)
label_counts = df['label'].value_counts()
colors = ['#2ecc71', '#e74c3c']
ax5.pie(label_counts, labels=['Normal', 'Cyberbullying'], autopct='%1.1f%%',
        colors=colors, startangle=90)
ax5.set_title('Distribusi Dataset', fontsize=12, fontweight='bold')

# 6. Top Features (kata-kata penting)
ax6 = plt.subplot(2, 3, 6)
feature_names = vectorizer.get_feature_names_out()
svm_coef = svm_model.coef_.toarray()[0]
top_indices = np.argsort(np.abs(svm_coef))[-10:]
top_features = [feature_names[i] for i in top_indices]
top_values = [svm_coef[i] for i in top_indices]

colors_bar = ['red' if x < 0 else 'green' for x in top_values]
ax6.barh(range(len(top_features)), top_values, color=colors_bar)
ax6.set_yticks(range(len(top_features)))
ax6.set_yticklabels(top_features)
ax6.set_title('Top 10 Fitur Penting (SVM)', fontsize=12, fontweight='bold')
ax6.set_xlabel('Koefisien')
ax6.grid(True, alpha=0.3, axis='x')

plt.tight_layout()
plt.savefig('cyberbullying_analysis.png', dpi=300, bbox_inches='tight')
print("   → Visualisasi disimpan: cyberbullying_analysis.png")
plt.show()

# ==================== STATISTIK LENGKAP ====================
print("\n" + "="*60)
print("RINGKASAN STATISTIK LENGKAP")
print("="*60)

stats_data = {
    'Metrik': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'CV Mean Accuracy'],
    'SVM': [
        f"{svm_metrics['Accuracy']:.4f}",
        f"{svm_metrics['Precision']:.4f}",
        f"{svm_metrics['Recall']:.4f}",
        f"{svm_metrics['F1-Score']:.4f}",
        f"{svm_cv.mean():.4f}"
    ],
    'Naive Bayes': [
        f"{nb_metrics['Accuracy']:.4f}",
        f"{nb_metrics['Precision']:.4f}",
        f"{nb_metrics['Recall']:.4f}",
        f"{nb_metrics['F1-Score']:.4f}",
        f"{nb_cv.mean():.4f}"
    ]
}

stats_df = pd.DataFrame(stats_data)
print("\n", stats_df.to_string(index=False))

# Menentukan model terbaik
if svm_metrics['Accuracy'] > nb_metrics['Accuracy']:
    best_model = "SVM"
    best_acc = svm_metrics['Accuracy']
else:
    best_model = "Naive Bayes"
    best_acc = nb_metrics['Accuracy']

print("\n" + "="*60)
print(f"MODEL TERBAIK: {best_model}")
print(f"Akurasi: {best_acc:.4f} ({best_acc*100:.2f}%)")
print("="*60)

# ==================== UJI PREDIKSI ====================
print("\n[8] UJI PREDIKSI DENGAN CONTOH KASUS...")

test_cases = [
    "terima kasih atas informasinya sangat membantu",
    "dasar bodoh goblok tidak berguna",
    "semangat terus berkarya",
    "jelek banget mending mati aja"
]

print("\nTesting dengan kasus baru:")
for i, case in enumerate(test_cases, 1):
    case_clean = preprocess_text(case)
    case_vec = vectorizer.transform([case_clean])
    
    svm_prediction = svm_model.predict(case_vec)[0]
    nb_prediction = nb_model.predict(case_vec)[0]
    
    print(f"\n{i}. Text: '{case}'")
    print(f"   SVM: {'CYBERBULLYING' if svm_prediction == 1 else 'NORMAL'}")
    print(f"   Naive Bayes: {'CYBERBULLYING' if nb_prediction == 1 else 'NORMAL'}")

print("\n" + "="*60)
print("ANALISIS SELESAI!")
print("="*60)

