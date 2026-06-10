import os
import numpy as np
from citire_knn import load_csv, split, histograma,load_test_csv, salveaza_submit
from knn import Knn

src_csv = "../date/train.csv"
src_imagini ="../date/train"

ids,labels = load_csv(src_csv)

id_train, labels_train, id_val, labels_val = split(ids,labels, p = 0.2)

x_train =histograma(src_imagini,id_train,32)
x_val = histograma(src_imagini, id_val, 32)

model = Knn(x_train, labels_train)
predicții_val = model.predict(x_val, k=5, type='L1')

acuratete = np.mean(predicții_val == labels_val) * 100
print(f"Acuratetea modelului K-NN pe setul de validare este: {acuratete:.2f}%")

src_test_csv = "../date/test.csv"
folder_test = "../date/test"

if os.path.exists(src_test_csv):

    ids_test = load_test_csv(src_test_csv)
    X_test = histograma(folder_test, ids_test, nr_bin=32)
    print("Modelul genereaza predictiile finale...")
    predictii_test = model.predict(X_test, k=5, type='L1')

    # 4. Salvarea fisierului text
    salveaza_submit(ids_test, predictii_test,"knn.csv")
else:
    print("Nu s-a gasit fisierul test.csv pentru generarea submisiei.")