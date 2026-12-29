from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split

#citesc fisierele csv care contin numele imaginilor si labelul asociat
train_df= pd.read_csv('/kaggle/input/datasets/alinavoronechi/signal-object-detection3/train.csv')
test_df = pd.read_csv('/kaggle/input/datasets/alinavoronechi/signal-object-detection3/test.csv')
#pathurile pt folderele cu imagini
train_dir='/kaggle/input/datasets/alinavoronechi/signal-object-detection3/train/'
test_dir ='/kaggle/input/datasets/alinavoronechi/signal-object-detection3/test/'
img_h, img_w= 128, 55 #dimensiunile imaginilor

#functie pentru incarcarea si prelucrarea imaginilor
def load_images(data, images_dir):
    images = []
    for name in data['id']:
        img = Image.open(f"{images_dir}/{name}")
        img = img.convert('L') #transform in grayscale
        img= img.resize((img_w, img_h)) #redimensionare pentru a avea toate aceeasi dimensiune in cazul in care exista imagini diferite
        #transform in matrice np si impart la 255 pentru a normaliza valorile pixelilor
        arr = np.array(img, dtype = np.float32)/255.0
        arr = arr[..., np.newaxis] #adaug o dimensiune goala la final pentru canalul de culoare adica un canal
        images.append(arr)
    return np.array(images)

print("incarc imaginile de train")
X = load_images(train_df, train_dir)
#scad 1 din etichete pentru a incepe numaratoarea de la 0
y= train_df['label'].values-1

print("incarc imaginile de test")
X_test = load_images(test_df, test_dir)

#split la date in train si val, stratify=y pentru impartirea even a claselor
X_train, X_val, y_train, y_val=train_test_split(X,y,test_size= 0.15, random_state = 42, stratify = y)

#knn lucreaza cu vectori nu cu matrici deci fac reshape
X_train = X_train.reshape(len(X_train),-1)
X_val = X_val.reshape(len(X_val), -1)
X_test = X_test.reshape(len(X_test), -1)

#normalizez datele, standardizare adica media devine 0 si deviatia devine 1 pentru a nu avea pixeli cu valori mari
scaler = StandardScaler()
scaler.fit(X_train) #calculeaza media si deviatia doar pe setul de train
X_train = scaler.transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

#antrenarea modelului knn
neighbors = 5
distanta='euclidean'
algoritm ='auto'
# folosesc toate kernelurile procesorului pt a merge mai rapid
knn = KNeighborsClassifier(n_neighbors = neighbors, metric = distanta, algorithm = algoritm, n_jobs = -1)
knn.fit(X_train,y_train)

#predictiile pe setul de validare si calculez acuratetea
val_preds = knn.predict(X_val)
acc = accuracy_score(y_val, val_preds)
print(f"knn validation accuracy: {acc:.4f}")

#creez matricea de confuzie pt setul de validare, adaug 1 pentru a corespunde labelurilor initiale, nu cele modificate pentru algoritm
matr = confusion_matrix(y_val+1, val_preds+1)
plt.figure()
sns.heatmap(matr, annot=True, fmt='d',cmap = 'Blues',xticklabels =[1,2,3,4,5], yticklabels = [1,2,3,4,5])
plt.xlabel('label prezis')
plt.ylabel('label real')
plt.title(f'matricea de confuzie {neighbors}-nn')
plt.show()

#generez predictiile pentru datele de test si salvez fisierul csv
test_preds = knn.predict(X_test)
pred_labels = test_preds+1

submission = pd.DataFrame({'id': test_df['id'], 'label': pred_labels})
submission.to_csv("submission_knn.csv", index = False)
