import numpy as np
import matplotlib.pyplot as plt
from typing import Callable
import mnist_loader
from mnist_loader import load_data_wrapper
from tqdm import tqdm
import os

def sigmoid(z: np.ndarray, pochodna: bool=False) -> np.ndarray:
    if not pochodna:
        return 1.0 / (1.0 + np.exp(-z))
    else:
        s = sigmoid(z)
        return s * (1.0 - s)

def softmax(z: np.ndarray, pochodna: bool=False) -> np.ndarray:
    e_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return e_z / np.sum(e_z, axis=1, keepdims=True)

def entropia_krzyzowa(y: np.ndarray, test: np.ndarray, pochodna: bool=False) -> float | np.ndarray:
    epsilon = 1e-12
    y = np.clip(y, epsilon, 1. - epsilon)
    N = y.shape[0]
    return -np.sum(test * np.log(y)) / N

class warstwa():
    def __init__(self, n: int, f_aktywacji: Callable|None):
        self.n = n
        self.f_aktywacji = f_aktywacji
        self.wagi = None
        self.a = None 
        self.z = None 

    def inicjuj(self, rozmiar_poprzedniej: int):
        m = rozmiar_poprzedniej
        self.wagi = np.random.normal(scale=np.sqrt(6/m), size=(m+1, self.n))

class warstwa_wejsciowa(warstwa):
    def __init__(self, n: int):
        super().__init__(n, None)
    
    def inicjuj(self, rozmiar_poprzedniej: int=0):
        pass
    
    def w_przod(self, wejscie: np.ndarray):
        if wejscie.shape[1] != self.n:
            raise ValueError(f"Wielkość wektora wejściowego {wejscie.shape} jest inna niż rozmiar warstwy {self.n}")
        self.a = wejscie

class warstwa_wyjsciowa(warstwa):
    def __init__(self, n: int, f_aktywacji: Callable):
        super().__init__(n, f_aktywacji)
    
    def w_przod(self, a_poprzedniej: np.ndarray):
        jedynki = np.ones((a_poprzedniej.shape[0], 1))
        a_z_jedynkami= np.hstack((jedynki, a_poprzedniej))
        self.z = a_z_jedynkami @ self.wagi
        self.a = self.f_aktywacji(self.z)

    def w_tyl(self, test: np.ndarray, a_poprzedniej: np.ndarray, krok: float):
        self.pochodna_z = (self.a - test) / len(test)
        jedynki = np.ones((a_poprzedniej.shape[0], 1))
        a_poprzed_jedynki = np.hstack((jedynki, a_poprzedniej))
        grad_w = a_poprzed_jedynki.T @ self.pochodna_z
        pochodna_dla_poprzedniej = self.pochodna_z @ self.wagi[1:, :].T
        self.wagi -= krok * grad_w
        return pochodna_dla_poprzedniej

class warstwa_ukryta(warstwa):
    def __init__(self, n: int, f_aktywacji: Callable = sigmoid):
        super().__init__(n, f_aktywacji)
    
    def w_przod(self, a_poprzedniej: np.ndarray):
        ones = np.ones((a_poprzedniej.shape[0], 1))
        a_z_jedynkami = np.hstack((ones, a_poprzedniej))
        self.z = a_z_jedynkami @ self.wagi
        self.a = self.f_aktywacji(self.z)

    def w_tyl(self, pochodna_nastepnej: np.ndarray, a_poprzedniej: np.ndarray, krok: float):
        dz = self.f_aktywacji(self.z, pochodna=True)
        self.pochodna_z = pochodna_nastepnej * dz
        jedynki = np.ones((a_poprzedniej.shape[0], 1))
        a_poprzed_jedynki = np.hstack((jedynki, a_poprzedniej))
        grad_w = a_poprzed_jedynki.T @ self.pochodna_z
        pochodna_dla_poprzedniej = self.pochodna_z @ self.wagi[1:, :].T
        self.wagi -= krok * grad_w
        
        return pochodna_dla_poprzedniej

class siec_neuronowa():
    def __init__(self, warstwy: tuple|list):
        self.warstwy = []
        self.warstwy.append(warstwy[0])
        m = warstwy[0].n
        for i in range(1, len(warstwy)):
            warstwa = warstwy[i]
            warstwa.inicjuj(m)
            self.warstwy.append(warstwa)
            m = warstwa.n

    def predict(self, x):
        aktywacja = x
        self.warstwy[0].w_przod(x) 
        
        for i in range(1, len(self.warstwy)):
            self.warstwy[i].w_przod(aktywacja)
            aktywacja = self.warstwy[i].a
        return aktywacja

    def fit(self, X_train: np.ndarray, Y_train: np.ndarray,
            validation: bool = False, 
            X_val : np.ndarray | None = None, Y_val : np.ndarray | None = None,
            krok: float = 1, epochs : int = 20, batch_size: int = 200, plot : bool = False,
            dynamic_step: bool = True):
        
        if validation and (X_val is None or Y_val is None):
             raise ValueError("Validation = True, musisz podać X_val i Y_val.")
        if not validation:
            X_val, Y_val = X_train, Y_train 
            
        N = X_train.shape[0]
        testy = []
        for k in range(1, epochs+1):
            step = krok
            if dynamic_step:
                step = krok / np.sqrt(k) 
            U = N // batch_size
            indeksy = np.arange(N)
            np.random.shuffle(indeksy)
            
            print(f"Epoka: {k}")
            for i in tqdm(range(U), desc='Postep'):
                batch_idx = indeksy[i*batch_size : (i+1)*batch_size]
                xb = X_train[batch_idx, :]
                yb = Y_train[batch_idx, :]
                
                # W przód
                aktywacje = [xb] 
                # Warstwa wejściowa
                self.warstwy[0].w_przod(xb)
                # Reszta warstw
                curr_input = xb
                for l_idx in range(1, len(self.warstwy)):
                    self.warstwy[l_idx].w_przod(curr_input)
                    curr_input = self.warstwy[l_idx].a
                    aktywacje.append(curr_input)
                
                # W tył
                delta = None 
                # Ostatnia warstwa 
                ostatnia = self.warstwy[-1]
                delta = ostatnia.w_tyl(yb, aktywacje[-2], step)
                # Warstwy ukryte 
                for l_idx in range(len(self.warstwy) - 2, 0, -1):
                    curr_layer = self.warstwy[l_idx]
                    prev_act = aktywacje[l_idx-1] 
                    delta = curr_layer.w_tyl(delta, prev_act, step)

            y_pred_val = self.predict(X_val)
            loss_function_val = entropia_krzyzowa(y_pred_val, Y_val)
            dokladnosc_val = np.mean(np.argmax(y_pred_val, axis=1) == np.argmax(Y_val, axis=1))

            print(f"Epoka: {k}, Strata: {loss_function_val:.4f}, Dokładność: {dokladnosc_val:.2%}")
            
            if plot:
                testy.append(loss_function_val)
                
        if plot:
            plt.plot(np.arange(1, epochs+1), testy, ls='-.')
            plt.title('Wartość funkcji straty po każdej epoce')
            plt.xlabel('Epoka')
            plt.ylabel('Strata')
            plt.grid(True)
            plt.show()

if __name__ == "__main__":

    os.chdir(os.path.dirname(os.path.abspath(__file__))) # Ustawiamy katalog roboczy
    
    training_data, validation_data, test_data = load_data_wrapper()
    training_data = list(training_data)
    validation_data = list(validation_data)
    test_data = list(test_data)


    siec = siec_neuronowa([
        warstwa_wejsciowa(784),
        warstwa_ukryta(100),          
        warstwa_wyjsciowa(10, softmax)
    ])

    
    X_train = np.hstack([x for x,y in training_data]).T
    Y_train = np.hstack([y for x,y in training_data]).T

    X_val = np.hstack([x for x,y in validation_data]).T
    Y_val = np.eye(10)[[y for x,y in validation_data]]

    X_test = np.hstack([x for x,y in test_data]).T
    Y_test = np.eye(10)[[y for _, y in test_data]]    

    siec.fit(X_train, Y_train,
            validation=True,
            X_val=X_val, Y_val=Y_val,
            epochs=20,
            batch_size=32,
            krok=0.1,
            plot=True)

    pred = siec.predict(X_test)
    dokladnosc = np.mean(np.argmax(pred, axis=1) == np.argmax(Y_test, axis=1))
    print(f"Dokładność:  {dokladnosc:.2%}")