import math
from collections import defaultdict, namedtuple
from random import choice

# MCTS 

class MCTS:
    def __init__(self, waga_eksploracji=1):
        self.Q = defaultdict(int)     # suma nagród 
        self.N = defaultdict(int)     # ile razy stan był odwiedzony
        self.dzieci = {}              # drzewo gry
        self.waga_eksploracji = waga_eksploracji

    def wybierz(self, wezel):                        # wybór najlepszego ruchu po symulacjach
        if wezel not in self.dzieci:
            return wezel.znajdz_losowe_dziecko()
        return max(self.dzieci[wezel], key=lambda n: self.Q[n] / self.N[n])

    def wykonaj_rozegranie(self, wezel):             # Jedna pełna iteracja MCTS: selekcja - ekspansja - symulacja - wsteczna propagacja
        sciezka = self._selekcja(wezel)
        lisc = sciezka[-1]
        self._ekspansja(lisc)
        nagroda = self._symulacja(lisc)
        self._wsteczna_propagacja(sciezka, nagroda)

    def _selekcja(self, wezel):                      # Schodzimy w dół drzewa, wybierając najlepsze ruchy (UCT)
        sciezka = []
        while True:
            sciezka.append(wezel)
            if wezel not in self.dzieci or not self.dzieci[wezel]:
                return sciezka
            wezel = self._uct_wybierz(wezel)

    def _ekspansja(self, wezel):                     # Dodajemy nowe możliwe ruchy do drzewa
        if wezel not in self.dzieci:
            self.dzieci[wezel] = wezel.znajdz_dzieci()

    def _symulacja(self, wezel):                     # Losowo rozgrywamy partię do końca
        odwroc = True
        while not wezel.koncowy:
            wezel = wezel.znajdz_losowe_dziecko()
            odwroc = not odwroc
        nagroda = wezel.nagroda()
        return 1 - nagroda if odwroc else nagroda

    def _wsteczna_propagacja(self, sciezka, nagroda):  # Aktualizujemy statystyki wszystkich węzłów na ścieżce
        for w in reversed(sciezka):
            self.N[w] += 1
            self.Q[w] += nagroda
            nagroda = 1 - nagroda

    def _uct_wybierz(self, wezel):                   # wybór najlepszego dziecka wg UCT (balans: sprawdzone ruchy a eksploracja nowych)
        logN = math.log(self.N[wezel])

        def uct(n):
            if self.N[n] == 0:
                return float("inf")
            return (
                self.Q[n] / self.N[n]
                + self.waga_eksploracji * math.sqrt(logN / self.N[n])
            )
        return max(self.dzieci[wezel], key=uct)


# Gra

PlanszaBase = namedtuple("Plansza", "pola tura zwyciezca koncowy")

class PlanszaKK(PlanszaBase):
    def znajdz_dzieci(self):  # Zwraca wszystkie możliwe ruchy z tej pozycji
        if self.koncowy:
            return set()
        return {self.wykonaj_ruch(i) for i, v in enumerate(self.pola) if v is None}

    def znajdz_losowe_dziecko(self): # Wybiera losowy ruch (potrzebne do symulacji)
        if self.koncowy:
            return None
        wolne = [i for i, v in enumerate(self.pola) if v is None]
        return self.wykonaj_ruch(choice(wolne))

    def nagroda(self):  # Zwraca wynik gry (0.5 za remis, 0 za przegrana)
        if self.zwyciezca is None:
            return 0.5
        return 0 if self.tura is (not self.zwyciezca) else 0

    def czy_koncowy(self):
        return self.koncowy

    def wykonaj_ruch(self, indeks):
        nowe = self.pola[:indeks] + (self.tura,) + self.pola[indeks + 1:]  # Tworzy nową planszę po wykonaniu ruchu
        zwyc = znajdz_zwyciezce(nowe)
        koniec = zwyc is not None or all(v is not None for v in nowe)
        return PlanszaKK(nowe, not self.tura, zwyc, koniec)

    def wyswietl(self):
        znaki = {True: "X", False: "O", None: " "} 
        p = [znaki[v] for v in self.pola]
        return (
            f" {p[0]} | {p[1]} | {p[2]} \n"
            f"-----------\n"
            f" {p[3]} | {p[4]} | {p[5]} \n"
            f"-----------\n"
            f" {p[6]} | {p[7]} | {p[8]} "
        )


def znajdz_zwyciezce(pola):        # Wszystkie linie wygranej
    for a, b, c in [
        (0, 1, 2), (3, 4, 5), (6, 7, 8),
        (0, 3, 6), (1, 4, 7), (2, 5, 8),
        (0, 4, 8), (2, 4, 6)
    ]:
        if pola[a] is not None and pola[a] == pola[b] == pola[c]:
            return pola[a]
    return None


def nowa_gra():
    return PlanszaKK((None,) * 9, True, None, False)


def graj():
    mcts = MCTS()
    plansza = nowa_gra()

    print("Gra w Kółko i Krzyżyk (MCTS)\n")
    print(plansza.wyswietl())

    while True:
        # Ruch gracza
        while True:
            try:
                w, k = map(int, input("\nTwój ruch (wiersz,kolumna 1-3, np. 1,1):").split(","))
                idx = 3 * (w - 1) + (k - 1)
                if plansza.pola[idx] is None:
                    break
                print("Pole zajęte")
            except:
                print("Błędny format")

        plansza = plansza.wykonaj_ruch(idx)
        print(plansza.wyswietl())

        if plansza.koncowy:
            break

        # Komputer
        print("\nRuch komputera")
        for _ in range(1000):
            mcts.wykonaj_rozegranie(plansza)

        plansza = mcts.wybierz(plansza)
        print(plansza.wyswietl())

        if plansza.koncowy:
            break

    print("\nKoniec gry:")
    if plansza.zwyciezca is True:
        print("Wygrałeś")
    elif plansza.zwyciezca is False:
        print("Przegrałeś")
    else:
        print("Remis")


if __name__ == "__main__":
    graj()
