import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from facenet_pytorch import InceptionResnetV1
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import joblib # Buat simpen model SVM
import numpy as np
import os

# --- KONFIGURASI ---
DATA_DIR = r"D:\User\Havidz Ridho\Project\tubes_deep_learning\Dataset_Tubes_DL\Train_Cropped"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. SETUP FACENET (SEBAGAI FEATURE EXTRACTOR)
print("Load FaceNet...")
# pretrained='vggface2' artinya dia udah pinter banget ngenalin struktur wajah
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(DEVICE)

# Transformasi Standar
data_transforms = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

dataset = datasets.ImageFolder(DATA_DIR, transform=data_transforms)
loader = DataLoader(dataset, batch_size=32, shuffle=False) # Jangan shuffle biar urut

# 2. EKSTRAKSI FITUR (EMBEDDINGS)
print("Mengekstrak Fitur Wajah (Embeddings)...")
embeddings = []
labels = []

with torch.no_grad():
    for img, label in loader:
        img = img.to(DEVICE)
        # Dapet vector 512 dimensi
        emb = resnet(img)
        embeddings.append(emb.cpu().numpy())
        labels.append(label.numpy())

embeddings = np.concatenate(embeddings)
labels = np.concatenate(labels)

print(f"Selesai! Shape data: {embeddings.shape}")

# 3. LATIH SVM (KLASIFIKATOR)
print("Melatih SVM Classifier...")
clf = SVC(kernel='linear', probability=True)
clf.fit(embeddings, labels)

# Cek Akurasi di Data Latih (Buat indikator aja)
acc = accuracy_score(labels, clf.predict(embeddings))
print(f"Training Accuracy (SVM): {acc*100:.2f}%")

# 4. SIMPAN HASIL
print("Menyimpan Model...")
# Kita simpan SVM-nya
joblib.dump(clf, 'svm_face_classifier.pkl')
# Kita simpan juga daftar nama kelasnya biar nanti bisa dipanggil
joblib.dump(dataset.classes, 'class_names.pkl')

print("✅ Selesai! Model SVM siap dipakai.")