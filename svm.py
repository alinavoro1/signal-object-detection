from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split

train_df = pd.read_csv('/kaggle/input/datasets/alinavoronechi/signal-object-detection3/train.csv')
test_df = pd.read_csv('/kaggle/input/datasets/alinavoronechi/signal-object-detection3/test.csv')
#pathurile pt folderele cu imagini
train_dir ='/kaggle/input/datasets/alinavoronechi/signal-object-detection3/train/'
test_dir ='/kaggle/input/datasets/alinavoronechi/signal-object-detection3/test/'
img_h, img_w = 128, 55 #dimensiunile imaginilor

#functie pentru incarcarea si prelucrarea imaginilor
def load_images(data, images_dir):
    images = []
    for name in data['id']:
        img = Image.open(f"{images_dir}/{name}")
        img = img.convert('L') #transform in grayscale
        img = img.resize((img_w, img_h)) #redimensionare pentru a avea toate aceeasi dimensiune in cazul in care exista imagini diferite
        #transform in matrice np si impart la 255 pentru a normaliza valorile pixelilor
        arr = np.array(img, dtype = np.float32)/255.0
        images.append(arr)
    return np.array(images)

print("incarc imaginile de train")
X= load_images(train_df, train_dir)
#scad 1 din etichete pentru a incepe numaratoarea de la 0
y = train_df['label'].values-1

print("incarc imaginile de test")
X_test = load_images(test_df, test_dir)

#split la date in train si val, stratify=y pentru impartirea even a claselor
X_train, X_val, y_train, y_val=train_test_split(X,y,test_size = 0.15, random_state = 42, stratify = y)

#functie care extrage caracteristicile de tip hog (histogram of gradients)
def extract_hog(images):
    features = []
    for img in images:
        #imparte imaginea in patrate de 8x8 pixeli si calculeaza directia si intensitatea marginilor
        #ajuta modelul sa vada clar conturul liniilor orizontale
        #pentru fiecare celula face o histograma cu 9 directii de orientare
        feat= hog(img, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),visualize=False)
        features.append(feat)
    return np.array(features)

print("extrag hog train")
X_train_hog = extract_hog(X_train)
print("extrag hog val")
X_val_hog = extract_hog(X_val)
print("extrag hog test")
X_test_hog = extract_hog(X_test)

#normalizez datele, standardizare adica media devine 0 si deviatia devine 1 pentru a nu avea pixeli cu valori mari
scaler = StandardScaler()
X_train_hog = scaler.fit_transform(X_train_hog) #media si deviatia calculata pe setul de antrenament
X_val_hog= scaler.transform(X_val_hog)
X_test_hog  = scaler.transform(X_test_hog)

#antrenarea modelului svm
c=100
kernel= 'rbf'
gamma= 0.001
svm= SVC(kernel=kernel, C=c, gamma=gamma, verbose=True)
svm.fit(X_train_hog, y_train)

#predictiile pe setul de validare si acuratetea
val_preds = svm.predict(X_val_hog)
acc= accuracy_score(y_val, val_preds)
print(f"svm validation accuracy: {acc:.4f}")

#creez matricea de confuzie pt setul de validare, adaug 1 pentru a corespunde labelurilor initiale, nu cele modificate pentru algoritm
matr = confusion_matrix(y_val+1, val_preds+1)
plt.figure(figsize=(8,6))
sns.heatmap(matr, annot=True, fmt='d', cmap = 'Blues',xticklabels = [1,2,3,4,5], yticklabels = [1,2,3,4,5])
plt.xlabel('y prezis')
plt.ylabel('y real')
plt.title(f'matricea de confuzie svm')
plt.show()

#generez predictiile pentru datele de test
test_preds= svm.predict(X_test_hog)
pred_labels = test_preds+1

#salvez fisierul csv
submission = pd.DataFrame({'id': test_df['id'], 'label' : pred_labels})
submission.to_csv("submission_svm.csv", index = False)
