import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from collections import Counter
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from citire import load_train_csv, load_test_csv, load_images, save_csv
from cnn import modelCNN
import math

def rata_lambda(warmup,epoci):
    def lr_lambda(ep):
        if ep< warmup:
            return (ep+1)/warmup
        progress = (ep-warmup)/(epoci-warmup)
        return 0.5*(1.0+math.cos(math.pi*progress))
    return lr_lambda

#modific pozele, reteaua nu face overfitting
def augumentare_b(x):
    #flip orizontal, de la stanga la dreapta
    if torch.rand(1).item()>0.5:#sansa de 50%
        x=torch.flip(x,dims=[3])
    #flip vertical, de sus in jos
    if torch.rand(1).item()>0.5:#sansa de 50%
        x=torch.flip(x,dims=[2])
    #adaug zgomot
    zgomot=torch.randn_like(x)*0.03#sansa de 3%
    x=x+zgomot
    #translatie
    if torch.rand(1).item()>0.5:
        shift_h= np.random.randint(-6,7)   
        shift_w= np.random.randint(-2,3)   
        x= torch.roll(x,shifts=(shift_h,shift_w),dims=(2,3))
    return x

#media predictiilor pe 4 variante ale imaginii
def tta_predict(model, images, batch_s, device):
    model.eval()
    toate_pred = []
    with torch.no_grad():
        for i in range(0, len(images), batch_s):
            imgs= torch.tensor(images[i:i+batch_s], dtype=torch.float32).to(device)
            #original
            rez= model(imgs)
            #flip orizontal (stanga-dreapta)
            rez= rez+model(torch.flip(imgs, dims=[3]))
            #flip vertical (sus-jos)
            rez= rez+model(torch.flip(imgs, dims=[2]))
            #flip ambele
            rez= rez+model(torch.flip(imgs, dims=[2, 3]))
            #media celor 4 variante
            rez= rez/4.0
            preds= rez.argmax(1).cpu().numpy()
            toate_pred.extend(preds)
    return np.array(toate_pred)

folder_train="../date/train"
csv_train="../date/train.csv"
epoci=80
batch=64

#gpu sau cpu
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device: ", device)

print("Citire date")
ids, lbls= load_train_csv(csv_train)
lbls= lbls - 1
imgs,med,dev= load_images(folder_train, ids)
#split pentru a putea face validare
x_t,x_v,y_t,y_v= train_test_split(imgs,lbls, test_size=0.2, stratify=lbls, random_state=42)

#greutati pe clase, in caz de nu sunt in numar egal
c= Counter(y_t)
total= len(y_t)
w= [total/(5 * c[i]) for i in range(5)]
tensor_w= torch.tensor(w,dtype=torch.float32).to(device)

model = modelCNN().to(device)

#rulam pe 2 placi video in paralel daca sunt disponibile
if torch.cuda.device_count() > 1:
    print(f"Folosim {torch.cuda.device_count()} GPU-uri cu DataParallel!")
    model = nn.DataParallel(model)
else:
    print("Un singur GPU (sau CPU) detectat.")

#functia care da eroarea
crit= nn.CrossEntropyLoss(weight=tensor_w)
optim_w = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = optim.lr_scheduler.LambdaLR(optim_w, rata_lambda(8, epoci))
best = 0.0
rabdare=20#daca trec 20 de epoci ne oprim
counter=0

#liste istoric
istoric_loss = []
istoric_ac_train = []
istoric_ac_val = []

print("\nAntrenament")
for epoca in range(epoci):
    model.train()
    loss_total= 0.0
    indici= np.random.permutation(len(x_t))
    for i in range(0,len(x_t), batch):
        b_idx= indici[i : i + batch]
        img_b= torch.tensor(x_t[b_idx], dtype=torch.float32).to(device)
        lbl_b= torch.tensor(y_t[b_idx], dtype=torch.long).to(device)
        img_b= augumentare_b(img_b)
        optim_w.zero_grad()
        predictii= model(img_b)
        eroare= crit(predictii, lbl_b)
        eroare.backward()
        #taiem din gradienti
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optim_w.step()
        loss_total+= eroare.item()*len(b_idx)
    eroare_medie = loss_total/len(x_t)
    istoric_loss.append(eroare_medie)
    #ajustam viteza de invatare
    scheduler.step()
    lr_curent = scheduler.get_last_lr()[0]

    #acuratete train
    model.eval()
    with torch.no_grad():
        sample= min(1000, len(x_t))
        poze_t= torch.tensor(x_t[:sample], dtype=torch.float32).to(device)
        etichete_t= torch.tensor(y_t[:sample], dtype=torch.long).to(device)
        predictii_t= model(poze_t)
        acuratete_train= (predictii_t.argmax(1) == etichete_t).sum().item()/sample*100
        istoric_ac_train.append(acuratete_train)

    #validare
    corecte_v = 0
    with torch.no_grad():
        for i in range(0, len(x_v), batch):
            poze_v = torch.tensor(x_v[i : i + batch], dtype=torch.float32).to(device)
            etichete_v = torch.tensor(y_v[i : i + batch], dtype=torch.long).to(device)
            predictii_v = model(poze_v)
            corecte_v += (predictii_v.argmax(1) == etichete_v).sum().item()
            
    acuratete_val = corecte_v / len(x_v) * 100
    istoric_ac_val.append(acuratete_val)
    
    print(f"Epoca {epoca+1:2d}/{epoci}  Eroare: {eroare_medie:.4f}  Train: {acuratete_train:.2f}%  Lr: {acuratete_val:.2f}% | Viteza: {lr_curent:.2e}")
    
    #salvare model + stop 
    if acuratete_val > best:
        best = acuratete_val
        model_pt = model.module if hasattr(model, 'module') else model
        torch.save(model_pt.state_dict(), "best.pth")
        counter= 0
    else:
        counter+= 1
        if counter >= rabdare and epoca > 40:
            print(f"Oprim antrenamentul la epoca {epoca+1}")
            break
        
print(f"\nTrain terminat. Best val: {best:.2f}%")
#grafice raport
print("\nGenerare grafice")

#grafic Acuratete
plt.figure(figsize=(10, 5))
plt.plot(istoric_ac_train, label='Acuratete Antrenare (Train)')
plt.plot(istoric_ac_val, label='Acuratete Validare (Val)')
plt.title('Curba de invatare - Acuratete')
plt.xlabel('Epoca')
plt.ylabel('Acuratete (%)')
plt.legend()
plt.grid(True)
plt.savefig('grafic_acuratete.png')
print("Salvat: grafic_acuratete.png")

#best pt matrice de confuzie
model_pt = model.module if hasattr(model, 'module') else model
model_pt.load_state_dict(torch.load("best.pth"))
model.eval()

#TTA pe validare
print("Evaluare finala cu TTA pe validare...")
t_pred= tta_predict(model, x_v, batch, device)
t_labels= y_v

#generare matrice de confuzie
cm= confusion_matrix(t_labels, t_pred)
disp= ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Clasa 1", "Clasa 2", "Clasa 3", "Clasa 4", "Clasa 5"])
fig, ax= plt.subplots(figsize=(8, 8))
disp.plot(cmap=plt.cm.Blues, values_format='d', ax=ax)
plt.title("Matrice de Confuzie (CNN)")
plt.savefig('matrice_confuzie.png')
print("Salvat: matrice_confuzie.png")

#predictii test
folder_test="../date/test"
csv_test="../date/test.csv"

print("\nCitire date test")
ids_test= load_test_csv(csv_test)
imgs_test,_,_ = load_images(folder_test, ids_test, med=med, dev=dev)

print("Predictii cu TTA pe test")
pred_test= tta_predict(model, imgs_test, batch, device)
pred_test= pred_test+1

save_csv(ids_test, pred_test, csv="cnn_tta.csv")

