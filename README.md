# Signal Object Detection

Clasificarea spectrogramelor de semnale radio după numărul de obiecte (linii orizontale) pe care le conțin. Am comparat trei abordări: o rețea convoluțională (CNN), K-Nearest Neighbors (KNN) și Support Vector Machine (SVM) cu trăsături HOG.

## Rezultate

| Model | Intrare | Acuratețe pe validare |
|---|---|---|
| **CNN** (PyTorch) | imagini RGB, cu augmentare | **75,10%** |
| SVM (kernel RBF) | trăsături HOG | 30,67% |
| KNN (k = 5) | pixeli în grayscale | 22,97% |

CNN-ul depășește clar ambele modele clasice. KNN compară imaginile pixel cu pixel și rezultatul lui e aproape de ghicitul la întâmplare (20% pentru 5 clase). HOG scoate în evidență liniile, dar SVM-ul tot nu reușește să le numere corect.

## Setul de date

- 15.500 de imagini de antrenament și 5.500 de test, RGBA, 55 × 128 pixeli
- 5 clase, aproximativ echilibrate: clasa 1 are 3.500 de imagini, clasele 2–5 au câte 3.000
- Fișierele `train.csv` și `test.csv` conțin coloanele `id` (numele imaginii) și `label` (1–5)
- Datele vin dintr-o competiție Kaggle și **nu sunt incluse** în repository

## Abordare

### Preprocesare
- Conversie RGBA → RGB (sau grayscale pentru KNN și SVM), redimensionare la 128 × 55, normalizare
- Împărțire stratificată 85% antrenare / 15% validare (`random_state=42`)
- Augmentare, doar pentru CNN și doar pe setul de antrenare:
  - translație mică: maxim 5% pe orizontală și 2% pe verticală, pentru că axa verticală reprezintă frecvența
  - `RandomErasing` cu probabilitate 0,3
- Am testat și flip-uri, rotații, zoom și color jitter. Toate au dat rezultate mai slabe.

### CNN
- 4 blocuri convoluționale cu câte 3 straturi `Conv 3×3 → BatchNorm → ReLU` fiecare și 64 → 128 → 256 → 512 filtre
- MaxPool 2×2 și Dropout2d(0,2) după primele trei blocuri
- `AdaptiveAvgPool2d` → două straturi fully connected (512 → 256, Dropout 0,4 / 0,3) → 5 clase
- `CrossEntropyLoss`, Adam (lr = 1e-3), `ReduceLROnPlateau` (factor 0,5, patience 5), batch 32
- Maxim 80 de epoci, cu early stopping (patience 15); se păstrează modelul cu cea mai bună acuratețe pe validare

<p align="center">
  <img src="images/cnn_accuracy.png" width="48%" alt="Acuratețe CNN per epocă">
  <img src="images/cnn_loss.png" width="48%" alt="Loss CNN per epocă">
</p>

<p align="center">
  <img src="images/cnn_confusion_matrix.png" width="55%" alt="Matricea de confuzie CNN">
</p>

Cele mai multe erori apar între clase vecine, de exemplu 4 ↔ 5 și 2 → 1. Modelul greșește mai ales cu o linie în plus sau în minus.

### SVM + HOG
- HOG: 9 orientări, celule de 8 × 8 și blocuri de 2 × 2, adică 2.700 de trăsături pe imagine
- `StandardScaler`, apoi `SVC(kernel='rbf', C=100, gamma=0.001)`

### KNN
- Imaginea în grayscale e transformată într-un vector de 7.040 de valori și standardizată
- `KNeighborsClassifier(n_neighbors=5, metric='euclidean')`

<p align="center">
  <img src="images/svm_confusion_matrix.png" width="48%" alt="Matricea de confuzie SVM">
  <img src="images/knn_confusion_matrix.png" width="48%" alt="Matricea de confuzie KNN">
</p>

## Hiperparametri testați

<details>
<summary>CNN</summary>

| Adam lr | Scheduler factor | Scheduler patience | Batch | Acuratețe |
|---|---|---|---|---|
| 0,001 | 0,5 | 5 | 32 | **75,10%** |
| 0,001 | 0,5 | 5 | 64 | 74,54% |
| 0,001 | 0,3 | 3 | 32 | 74,41% |
| 0,0001 | 0,5 | 5 | 32 | 73,98% |

</details>

<details>
<summary>SVM</summary>

| Kernel | C | Gamma | Acuratețe |
|---|---|---|---|
| rbf | 100 | 0,001 | **30,67%** |
| rbf | 100 | scale | 30,41% |
| rbf | 10 | scale | 30,32% |
| rbf | 100 | 0,0001 | 30,02% |

</details>

<details>
<summary>KNN</summary>

| k | Algoritm | Distanță | Acuratețe |
|---|---|---|---|
| 5 | auto | euclidean | **22,97%** |
| 20 | ball_tree | manhattan | 22,88% |
| 15 | ball_tree | manhattan | 22,62% |
| 10 | auto | manhattan | 22,11% |
| 10 | auto | euclidean | 22,11% |

</details>

## Structura proiectului

```
├── cnn.py          # rețeaua convoluțională (PyTorch)
├── svm.py          # SVM cu trăsături HOG
├── knn.py          # K-Nearest Neighbors
├── images/         # grafice și matrici de confuzie
└── Voronetchi_Alina-Elena_231_doc.pdf   # documentația completă
```

## Rulare

Scripturile au fost scrise pentru Kaggle, iar căile către date sunt de forma `/kaggle/input/...`. Ca să le rulezi local, modifică variabilele `train_df`, `test_df`, `train_dir` și `test_dir` de la începutul fiecărui fișier.

```bash
pip install -r requirements.txt
python cnn.py   # e recomandat un GPU
python svm.py
python knn.py
```

Fiecare script afișează matricea de confuzie pe setul de validare și scrie un fișier CSV cu predicțiile pentru setul de test.

## Autor

Voronetchi Alina-Elena, grupa 231
