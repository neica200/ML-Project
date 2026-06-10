import os
import numpy as np
from PIL import Image

#incarc train.csv
def load_train_csv(csv):
    ids,labels =[], []
    with open(csv, 'r') as f:
        for l in f.readlines()[1:]: #sar prima linie cu titlu
            l=l.strip()
            id,label= l.split(',')
            ids.append(id)
            labels.append(int(label))
    return np.array(ids), np.array(labels)

#incarc test.csv
def load_test_csv(csv):
    ids=[]
    with open(csv,'r') as f:
        for l in f.readlines()[1:]:
            l = l.strip()
            if l:
                ids.append(l)
    return np.array(ids)

#incarca pozele
def load_images(folder,ids,med=None,dev=None):
    imgs=[]
    for id in ids:
        f= os.path.join(folder, str(id))
        img= Image.open(f).convert('RGB') #deschid poza ca RGB 
        m= np.array(img,dtype=np.float32) #(inaltime,latime,canale)
        #iau poza dar fara canalele rosu si albastru, fundalul e mov, movul nu contine verde
        mv= m[:,:,1] 
        imgs.append(mv)
    date= np.array(imgs,dtype=np.float32) #(numar poze,inaltime,latime)
    date/=255 #pixelii iau valori intre 0 si 255, impart la 255 devine [0,1]

    if med is None:
        med= date.mean() #media
        dev= date.std() #deviatia standard
    date= (date-med)/dev #normalizare
    date= date[:,np.newaxis,:,:] #(numar poze,canal=1(verde),inaltime,latime)
    return date, med, dev

#salveaza predictiile
def save_csv(ids,pred,csv="cnn.csv"):
    with open(csv,'w') as f:
        f.write("id,label\n")
        for id,pred in zip(ids,pred):
            f.write(f"{id},{pred}\n")
    print(f"{csv} salvat")
    



    
