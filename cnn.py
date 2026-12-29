import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import seaborn as sns
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms


#citesc fisierele csv care contin numele imaginilor si labelul asociat
train_df =pd.read_csv('/kaggle/input/datasets/alinavoronechi/signal-object-detection3/train.csv')
test_df  = pd.read_csv('/kaggle/input/datasets/alinavoronechi/signal-object-detection3/test.csv')

#setez seed pentru a nu genera numere aleatoare la fiecare rulare si rezultatele sa nu difere
torch.manual_seed(42)
np.random.seed(42)


img_h, img_w = 128, 55 #dimensiunile imaginilor, imaginile originale au 128x55 deci nu le modifica
# dar pentru a fi sigura ca toate vor avea aceeasi dimensiune
marime_batch= 32 # nr de imagini procesate deodata de model, dupa fiecare 32 imagini modelul isi actualizeaza weightsurile
nr_epoci = 80
nr_clase = 5 #cele 5 clase corespunzatoare nr ului de obiecte din imagine
lr =1e-3

#pathurile pt folderele cu imagini
train_dir='/kaggle/input/datasets/alinavoronechi/signal-object-detection3/train'
test_dir='/kaggle/input/datasets/alinavoronechi/signal-object-detection3/test'

#verific daca am gpu disponibi, altfel folosesc cpu
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

mean = [0.485, 0.456, 0.406] #valorile de normalizare pentru canalele rgb, pixelii sa fie centrati in jurul valorii 0
std = [0.229, 0.224, 0.225]

#deoarece datele reprezinta semnale unde axa verticala corespunde frecventei, am evitata rotatiile si am trasnlatat imaginile, cat mai putin pe verticala pentru a nu distruge semnalul
#am facut si random erasing pentru ca modelul sa invete din imagine chiar si atunci cand unele parti lipsesc

train_transform = transforms.Compose([
    transforms.Resize((img_h, img_w)), #redimensionarea, nu face nimic daca imaginile sunt deja de aceasta dimensiune, dar sa fiu sigura
    transforms.RandomAffine(degrees = 0, translate = (0.05, 0.02)),
    #mut imaginea aleator pe orizontala si verticala
    #verticala foarte mica pentru ca pe verticala sunt frecventele semnalului si nu vrem sa le deplasam mult
    # fara rotatie
    transforms.ToTensor(), #transform in tensor pytorch
    transforms.Normalize(mean=mean, std=std), #normalizarea folosind mean si std de mai sus
    transforms.RandomErasing(p=0.3, scale = (0.02, 0.1))
    #sterge zone random din imagine, pentru a nu depinde de o singura zona a imaginii, modelul trebuie sa recunoasca semnalul din restul informatiei disponibile
])

val_transform = transforms.Compose([
    transforms.Resize((img_h, img_w)),
    transforms.ToTensor(),
    transforms.Normalize(mean=mean, std=std)
    #nu aplic augmentare pentru ca lucrez pe imaginile originale la validare
])
#definesc un dataset care sa stie cum sa citeasca imaginile
class ImageDataset(Dataset):
    def __init__(self, df, img_dir, transformari=None, is_test=False):
        self.img_labels = df #dataframe ul  cu id urile si label urile
        self.img_dir = img_dir #folderul cu imaginile
        self.transformari = transformari #transformarile de aplicat
        self.is_test = is_test  #daca e set de test nu am label uri

    def __len__(self):
        #returneaza numarul total de imagini din dataset pentru ca pytorch sa stie cate batch-uri sa creeze
        return len(self.img_labels)

    def __getitem__(self, idx):
        #returneaza o sg imagine si labelul ei dupa index
        #apelata de dataloader pentru fiecare imagine din batch
        img_path = os.path.join(self.img_dir, self.img_labels.iloc[idx]['id'])
        image = Image.open(img_path)
        image = image.convert('RGB') # convertesc la rgb din rgba, elimin transparenta

        if self.transformari:
            image = self.transformari(image)
        #aplic transformarile de mai sus

        if self.is_test:
            return image # pt setul de test nu avem label si returnam doar imaginea

        label = int(self.img_labels.iloc[idx]['label']) -1
        #scad 1 din label uri pentru crossentropy care se asteapta la labeluri incepand cu 0
        return image, label

train_set, val_set= train_test_split(train_df, test_size=0.15, random_state=42, stratify=train_df['label'])
#impart datele in train 85% si validare 15%, acelasi split la fiecare rulare, si impartirea even a claselor in split

train_data = ImageDataset(train_set.reset_index(drop = True), train_dir, transformari= train_transform)
val_data = ImageDataset(val_set.reset_index(drop = True), train_dir, transformari = val_transform)
test_data = ImageDataset(test_df, test_dir, transformari=val_transform, is_test=True)
#creez dataseturile folosind clasa definita sus, reset index pentru ca dupa split indexurile nu mai sunt consecutive

train_dataloader= DataLoader(train_data,batch_size= marime_batch, shuffle=True, num_workers=2)
val_dataloader = DataLoader(val_data, batch_size = marime_batch, shuffle=False, num_workers=2)
test_dataloader = DataLoader(test_data, batch_size = marime_batch, shuffle=False, num_workers=2)
#dataloaderul trimite batchuri de imagini catre model
#shuffle doar la train pentru a nu primi mereu imaginile in aceeasi ordine
#fara shuffle la val si test pt ordinte consistenta la evaluare
#2 procese paralele care incarca imaginile, in tp ce gpu proceseaza batchul curent, cpu pregateste urmatorul batch


#modelul este format din 4 blocuri convolutionale din ce in ce mai adanci
#primele blocuri extrag forme si contururi de baza
#ultimele blocuri combina informatiile si extrage detalii mai profunde si forme mai complexe
#la sfarsit adun toata informatia gasita si o trec printr-un filtru final care decide carei clase din cele 5 ii apartine imaginea
#ca sa ma asigur ca modelul chiar invata am folosit dropout care opreste la intamplare anumiti neuroni,
#iar daca modelul nu se mai imbunatateste opresc antrenarea mai devreme

#am ales sa folosesc 3 convolutii in blocuri, deoarece am observat ca atunci cand am trecut de la 2 convolutii la 3 per bloc
#modelul a invatat mai bine si mai rapid. motivul este ca 3 convolutii succesive maresc 'campul vizual' al retelei asupra imaginii
#si ii ofera o capacitate mai mare de a filtra zgomotul si de a recunoaste pattern uri mai complexe din semnal
model = nn.Sequential(
    ##blocul 1
    nn.Conv2d(3,64, kernel_size = 3, padding = 1), #64 de filtre de size 3x3 pixeli si 3 canale de intrare, fiecare filtru detecteaza un pattern diferit
    nn.BatchNorm2d(64), #normalizeaza valorile dupa convolutie, altfel valorile pot deveni foarte mari sau foarte mici
    nn.ReLU(), #fct de activare
    nn.Conv2d(64,64, kernel_size =3, padding =1),
    # a doua convolutie combina patternurile detectate de prima, prima detecta margini simple, a doua le combina in forme mai complexe
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.Conv2d(64,64, kernel_size =3, padding = 1),
    #a treia convolutie, patternuri si mai complexe
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.MaxPool2d(2,2), # reduce dimensiunea imaginii la jumatate, pastreaza valoarea maxima in zone de 2x2 pixeli , pt ca valoarea maxima este un pattern puternic detectat
    nn.Dropout2d(0.2), #dezactivez aleator 20% din canale la fiecare pas pentru a preveni overfitting, reteaua nu ar trebui sa depinda de anumiti neuroni

    #blocul 2
    nn.Conv2d(64,128, kernel_size = 3, padding = 1), #maresc nr de filtre pt a detecta mai multe patternuri diferite
    #patternuri mai abstracte
    nn.BatchNorm2d(128),
    nn.ReLU(),
    nn.Conv2d(128,128, kernel_size = 3, padding = 1),
    nn.BatchNorm2d(128),
    nn.ReLU(),
    nn.Conv2d(128,128, kernel_size = 3, padding = 1),
    nn.BatchNorm2d(128),
    nn.ReLU(),
    nn.MaxPool2d(2,2), #reduc iar la jumatate dimensiunea imaginii
    nn.Dropout2d(0.2),

    #blocul 3, 3 conv cu 256 filtre
    nn.Conv2d(128, 256, kernel_size = 3, padding = 1), #continui acelasi proces ca inainte pentru urmatoarele 2 blocuri
    nn.BatchNorm2d(256),
    nn.ReLU(),
    nn.Conv2d(256, 256, kernel_size = 3, padding = 1),
    nn.BatchNorm2d(256),
    nn.ReLU(),
    nn.Conv2d(256, 256, kernel_size = 3, padding= 1),
    nn.BatchNorm2d(256),
    nn.ReLU(),
    nn.MaxPool2d(2, 2),
    nn.Dropout2d(0.2),

    #blocul 4, 3 conv cu 512 filtre
    nn.Conv2d(256,512, kernel_size = 3, padding =1),
    nn.BatchNorm2d(512),
    nn.ReLU(),
    nn.Conv2d(512,512, kernel_size = 3, padding = 1),
    nn.BatchNorm2d(512),
    nn.ReLU(),
    nn.Conv2d(512,512, kernel_size = 3, padding = 1),
    nn.BatchNorm2d(512),
    nn.ReLU(),
    #fara maxpool pentru a nu pierde toata informatia ramasa

    #clasificarea
    nn.AdaptiveAvgPool2d(1), #face media tuturor valorilor din fiecare canal
    nn.Flatten(), #transform intr-un vector 1d pentru a putea fi citita de ultimii neuroni

    #neuronii finali care iau sirul de numere si calculeaza scorurile
    nn.Linear(512, 512),
    nn.BatchNorm1d(512),
    nn.ReLU(),
    nn.Dropout(0.4), #dropout mai mare pentru a fi siguri ca modelul nu invata pe de rost datele
    nn.Linear(512, 256),
    nn.BatchNorm1d(256),
    nn.ReLU(),
    nn.Dropout(0.3),
    #reducem totul la exact 5 numere corespunzatoare celor 5 clase
    #cel mai mare numar din cele 5 va fi labelul prezis de model
    nn.Linear(256, nr_clase)
).to(device)

#fct de loss , cu cat modelul e mai aproape de raspunsurile corecte, loss ul este mai mic
loss_function = nn.CrossEntropyLoss()
#algoritmul care actualizeaza weigths urile modelului, foloseste gradientii calculati de loss.backwards()
#adam adapteaza lr ul pentru feicare parametru individual
optimizer= optim.Adam(model.parameters(), lr=lr)
#cand modelul stagneaza reduce lr-ul automat, cu un pateince de 5 epoci inainte de a face modificare
scheduler= optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', factor = 0.5, patience = 5, min_lr = 1e-6)

best_val_acc= 0.0
counter_patience = 0 #tinem evidenta celui mai bun model si a epocilor

train_accuracies = []
val_accuracies = []
train_losses = []
val_losses = [] #liste pentru salvarea istoricului antrenarii, pt grafice
patience = 15 #pentru early stopping in cazul ca acuratetea pe validarea nu se mai imbunatateste

for epoca in range(nr_epoci):
    model.train(True) #punem modelul in modul antrenament, activeaza dropout si batch normalzation din model
    corecte = 0
    total = 0
    crt_loss = 0.0

    for batch, (image_batch, labels_batch) in enumerate(train_dataloader):
        image_batch = image_batch.to(device)
        labels_batch = labels_batch.to(device) #mut datele pe acelasi device ca modelul

        optimizer.zero_grad() #resetez gradientii la 0 inainte de fiecare batch pentru ca altfel se acumuleaza si gradientii anteriori se aduna la cei curenti
        predictions = model(image_batch) #forward pass
        loss = loss_function(predictions, labels_batch) #cate de gresite sunt predictiile
        loss.backward() #backward pass caluleaza gradientii prin backpropagation
        optimizer.step() #actualizarea parametrilor

        crt_loss+= loss.item() #adunam lossul pentru a calcula media la sf epocii
        corecte+= (predictions.argmax(1) == labels_batch).type(torch.float).sum().item()
        #luam indexul cu scorul maxim pt fiecare imagine si compar cu labelul real
        total += labels_batch.size(0) # numaram totalul imaginilor procesate

    train_accuracy = corecte/total
    train_loss = crt_loss/len(train_dataloader) #acuratetea si loss ul mediu pentru toata epoca

    model.eval()
    #punem modelul in modul evaluare, dropout dezactivat
    corecte, total, crt_loss = 0, 0, 0.0

    with torch.no_grad():
        #dezactivam calculul gradientilor la validare
        for image_batch, labels_batch in val_dataloader:
            image_batch = image_batch.to(device)
            labels_batch = labels_batch.to(device)

            predictions = model(image_batch)
            loss = loss_function(predictions, labels_batch)
            crt_loss+= loss.item()

            corecte+=(predictions.argmax(1) == labels_batch).type(torch.float).sum().item()
            total+= labels_batch.size(0)

        val_accuracy = corecte/ total
        val_loss = crt_loss/len(val_dataloader)

    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)
    train_losses.append(train_loss)
    val_losses.append(val_loss) #salvam informatiile gasite pentru aceasta epoca

    scheduler.step(val_accuracy)#anuntam scheduler ul despre val_accuracy din epoca curenta pentru a reduce lr ul daca este cazul
    print(f"epoca {epoca + 1}/ {nr_epoci} -- train loss : {train_loss:.4f}, acc : {train_accuracy:.4f} --  val loss : {val_loss:.4f}, acc : {val_accuracy:.4f} ")

    if val_accuracy > best_val_acc:
        best_val_acc= val_accuracy
        torch.save(model.state_dict(),"best_model.pth")
        #salvam weights urile modelului cel mai bun de la momentul actual (cu val_accuracy ul cel mai bun) pe disk
        counter_patience = 0
    else:
        counter_patience+= 1
        if counter_patience >= patience:
            print(f"early stopping la epoca {epoca + 1}")
            break
            #opresc antrenarea daca nu s-a imbunatatit in ultimele 15 epoci


model.load_state_dict(torch.load("best_model.pth"))
#incarc wieights urile celui mai bun model salvat, nu pe ultimul pentru ca ultimele epoci posibil sa fi inrautatit predictile
model.eval()

predictii_val = []
val_real = []
with torch.no_grad():
    #predictiile pentru datele de validare cu modelul final pentru a realiza matricea de confuzie
    for image_batch, labels_batch in val_dataloader:
        image_batch = image_batch.to(device)
        labels_batch = labels_batch.to(device)
        pred = model(image_batch)
        predictii_val.extend(pred.argmax(1).cpu().numpy())
        val_real.extend(labels_batch.cpu().numpy())
        #salvez pentru fiecare imagine din batch ul curent label ul prezis de model si label ul real

predictii_val = np.array(predictii_val) + 1
val_real = np.array(val_real)+ 1 #transform inapoi in valorile de la 1 la 5 pentru afisare

matrice_confuzie = confusion_matrix(val_real, predictii_val)
#matricea de confuzie pentru a vizualiza unde greseste modelul
#randul - clasa reala si coloana - clasa prezisa, pe diagonala principala - predictiile corecte
plt.figure()
sns.heatmap(matrice_confuzie, annot=True, cmap='Blues', fmt = 'd',xticklabels= [1,2,3,4,5], yticklabels=[1,2,3,4,5])
plt.xlabel('label prezis')
plt.ylabel('label real')
plt.title('matricea de confuzie')
plt.show()

predictii = []
with torch.no_grad():
    for image_batch in test_dataloader:
        image_batch = image_batch.to(device)
        pred = model(image_batch)
        predictii.extend(pred.argmax(1).cpu().numpy())

predictii = np.array(predictii)+1 #predictiile pe datele de test pe care le transform de asemenea in valori de la 1 la 5
#salvez fisierul sv cu predictiile
submission = pd.DataFrame({'id': test_df['id'], 'label': predictii})
submission.to_csv('submission.csv', index=False)