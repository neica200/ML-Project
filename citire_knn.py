import numpy as np
import os
from PIL import Image
import matplotlib.pyplot as plt
def load_csv(src):
    ids, labels = [], []
    with open(src, 'r') as f:
        for line in f.readlines()[1:]:
            line = line.strip()
            if not line:
                continue
            id_, label = line.split(',')
            ids.append(id_)
            labels.append(int(label))
    return np.array(ids), np.array(labels)

def load_test_csv(src):
    ids = []
    with open(src, 'r') as f:
        for line in f.readlines()[1:]:
            line = line.strip()
            if line:
                ids.append(line)
    return np.array(ids)

#imparte datele in date de antrenament si validare
def split(ids, labels, p=0.2, seed=42):
    np.random.seed(seed)

    id_train, labels_train = [], []
    id_val, labels_val = [], []
    clase = np.unique(labels)

    for c in clase:
        idx = np.where(labels == c)[0]

        #shuffle ca sa alegem aleatoriu
        np.random.shuffle(idx)

        n = int(len(idx) * p)
        idx_val = idx[:n]
        idx_train = idx[n:]

        id_train.extend(ids[idx_train])
        labels_train.extend(labels[idx_train])

        id_val.extend(ids[idx_val])
        labels_val.extend(labels[idx_val])

    return (np.array(id_train), np.array(labels_train),
            np.array(id_val), np.array(labels_val))


#calculeaza histograma din imagine, ignora fundal negru
def histograma(src, nr_bin = 32):
    img = plt.imread(src)

    #alb negru
    if len(img.shape) == 3:
        img = np.mean(img, axis=2)

    pixeli = img.ravel() #din matrice in vector
    pixeli_semnal = pixeli[pixeli>0.1]
    h, bins = np.histogram(pixeli_semnal, bins=nr_bin, range=(0.1, 1.0))
    h = h/np.sum(h) #normalizare
    return h

def salveaza_submit(ids, predictii, src="submisie.csv"):
    with open(src, 'w') as f:
        f.write("id,label\n")
        for id_, pred in zip(ids, predictii):
            f.write(f"{id_},{pred}\n")
    print(f"Salvat: {src}")






