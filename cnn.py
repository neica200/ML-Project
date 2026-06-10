import numpy as np
import torch
import torch.nn as nn

class modelCNN(nn.Module):
    def __init__(self):
        super(modelCNN,self).__init__()

        #functia de activare, anuleaza din valorile negative 
        self.gelu= nn.GELU()      
        #pool, imparte in jumate imaginea
        self.pool= nn.MaxPool2d(2,2)

        #primul bloc, axat pe linii
        
        #strat pt linii orizontale, primeste 1 canal, scoate 16, forma 1x7
        self.stratc1= nn.Conv2d(in_channels=1,out_channels=16,kernel_size=(1,7),padding=(0,3))
        #normalizare pt a stabiliza cele 16 canale
        self.norm1= nn.BatchNorm2d(16)
        

        #strat pt linii verticale, primeste 1 canal, scoate 16, forma 7x1
        self.stratc2= nn.Conv2d(in_channels=1,out_channels=16,kernel_size=(7,1),padding=(3,0))
        #normalizare pt a stabiliza cele 16 canale
        self.norm2= nn.BatchNorm2d(16)

        #strat pt linii oblice, primeste 1 canal, scoate 16, forma 5x5 dar cu spatii de la dilation
        self.stratc3= nn.Conv2d(in_channels=1,out_channels=16,kernel_size=3,padding=2,dilation=2)
        #normalizare pt a stabiliza cele 16 canale
        self.norm3= nn.BatchNorm2d(16)

        #strat care combina toate straturile pentru linii, primeste 48 de canale, scoate 64, 3x3
        self.stratc4= nn.Conv2d(in_channels=48,out_channels=64,kernel_size=3,padding=1)
        #normalizare pt a stabiliza cele 64 de canale
        self.norm4= nn.BatchNorm2d(64)

        #al doilea bloc
        #strat care primeste 64 de canale, scoate 128, 3x3
        self.stratc5= nn.Conv2d(in_channels=64,out_channels=128,kernel_size=3,padding=1,bias=False)
        #normalizare pt a stabiliza cele 64 de canale
        self.norm5= nn.BatchNorm2d(128)

        #bloc rezidual in caz ca incepe sa uite informatie relevanta si ce gaseste dupa nu ajuta
        #strat pentru scurtatura 1, pt a pastra info original
        self.scurt11= nn.Conv2d(in_channels=128,out_channels=128,kernel_size=3,padding=1,bias=False)
        #normalizare pt a stabiliza cele 128 de canale
        self.norms11 = nn.BatchNorm2d(128)
        #dropout, oprim 10% din neuroni, prevenim overfit
        self.drop1=nn.Dropout2d(p=0.1)
         #strat pentru scurtatura 1, pt a pastra info original
        self.scurt12= nn.Conv2d(in_channels=128,out_channels=128,kernel_size=3,padding=1,bias=False)
        #normalizare pt a stabiliza cele 128 de canale
        self.norms12 = nn.BatchNorm2d(128)

        #al treilea bloc
        #strat care primeste 128 de canale, scoate 256, 3x3
        self.stratc6= nn.Conv2d(in_channels=128,out_channels=256,kernel_size=3,padding=1,bias=False)
        #normalizare pt a stabiliza cele 256 de canale
        self.norm6= nn.BatchNorm2d(256)
        #dropout, oprim 15% din neuroni, prevenim overfit
        self.drop2=nn.Dropout2d(p=0.15)
        
        #strat pt scurtatura 2, pt a pastra info original
        self.scurt21= nn.Conv2d(in_channels=256,out_channels=256,kernel_size=3,padding=1,bias=False)
        #normalizare pt a stabiliza cele 256 de canale
        self.norms21 = nn.BatchNorm2d(256)
        #dropout, oprim 15% din neuroni, prevenim overfit
        self.drop3= nn.Dropout2d(p=0.15)
        #strat pt scurtatura 2, pt a pastra info original
        self.scurt22= nn.Conv2d(in_channels=256,out_channels=256,kernel_size=3,padding=1,bias=False)
        #normalizare pt a stabiliza cele 256 de canale
        self.norms22 = nn.BatchNorm2d(256)

        #strat pt scurtatura 3, pt a pastra info original
        self.scurt31= nn.Conv2d(in_channels=256,out_channels=256,kernel_size=3,padding=1,bias=False)
        #normalizare pt a stabiliza cele 256 de canale
        self.norms31 = nn.BatchNorm2d(256)
        #dropout, oprim 15% din neuroni, prevenim overfit
        self.drop3= nn.Dropout2d(p=0.15)
        #strat pt scurtatura 2, pt a pastra info original
        self.scurt32= nn.Conv2d(in_channels=256,out_channels=256,kernel_size=3,padding=1,bias=False)
        #normalizare pt a stabiliza cele 256 de canale
        self.norms32 = nn.BatchNorm2d(256)
        

        #pool, transforma intr-un singur pixel
        self.gap= nn.AdaptiveAvgPool2d((1,1))

        #bloc clasificare
        #strat de aplatizare
        self.plat= nn.Flatten()
        #dropout, oprim 40% din neuroni, prevenim overfit
        self.dropc1= nn.Dropout(0.4)
        #strat liniar,uneste tot
        self.lin=nn.Linear(256,128)
        #dropout, oprim 30% din neuroni, prevenim overfit
        self.dropc2= nn.Dropout(0.3)
        #strat liniar,uneste tot
        self.l2= nn.Linear(128,5)

        self._init_weights()

    #initializare Kaiming Normal, stabilizeaza antrenamentul
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self,x):
        #primul bloc
        ori=self.stratc1(x)
        ori=self.norm1(ori)
        ori=self.gelu(ori)

        ver=self.stratc2(x)
        ver=self.norm2(ver)
        ver=self.gelu(ver)

        obli=self.stratc3(x)
        obli=self.norm3(obli)
        obli=self.gelu(obli)

        #combina cele 3 straturi specializate
        x=torch.cat([ori,ver,obli],dim=1)

        x=self.stratc4(x)
        x=self.norm4(x)
        x=self.gelu(x)
        x=self.pool(x)

        #al doilea bloc
        x=self.stratc5(x)
        x=self.norm5(x)
        x=self.gelu(x)
        x=self.drop1(x)

        #bloc rezidual
        res = x
        res=self.scurt11(res)
        res=self.norms11(res)
        res=self.gelu(res)
        res=self.drop1(res)
        res=self.scurt12(res)
        res=self.norms12(res)
        x = x+res
        x=self.gelu(x)


        x=self.pool(x)

        #al treilea bloc
        x=self.stratc6(x)
        x=self.norm6(x)
        x=self.gelu(x)
        x=self.drop2(x)

        #bloc rezidual
        res = x
        res=self.scurt21(res)
        res=self.norms21(res)
        res=self.gelu(res)
        res=self.drop2 (res) 
        res=self.scurt22(res)
        res=self.norms22(res)
        x = x+res

        #bloc rezidual
        res = x
        res=self.scurt31(res)
        res=self.norms31(res)
        res=self.gelu(res)
        res=self.drop2(res)
        res=self.scurt32(res)
        res=self.norms32(res)
        x = x+res
        x=self.gelu(x)

        #bloc clasificare
        x=self.gap(x)
        x=self.plat(x)
        x=self.dropc1(x)
        x=self.lin(x)
        x=self.gelu(x)
        x=self.dropc2(x)
        x=self.l2(x)
        return x        
        
        


        
        
        


















        


        


   