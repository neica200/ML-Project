import numpy as np
class Knn:
    def __init__(self,x_train,y_train):
        self.x_train= x_train
        self.y_train= y_train

    def predict(self,x_test,k=3,type='L2'):
        predictii = []
        for sample in x_test:
            if type=='L1':
                dist= np.sum(np.abs(self.x_train - sample), axis = 1)#Manhattan
            else:
                dist= np.sqrt(np.sum((self.x_train - sample) ** 2, axis=1))#Euclidiana
            #inidci si etichete vecini
            idx_v = np.argsort(dist)[:k]
            label_v = self.y_train[idx_v]
            #vot majoritar
            w = np.argmax(np.bincount(label_v))
            predictii.append(w)
        return np.array(predictii)