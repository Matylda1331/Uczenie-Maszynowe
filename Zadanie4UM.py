import math

# Plansza
def wyswietl_plansze(plansza):
    print()
    print(plansza[0], "|", plansza[1], "|", plansza[2])
    print("---------")
    print(plansza[3], "|", plansza[4], "|", plansza[5])
    print("---------")
    print(plansza[6], "|", plansza[7], "|", plansza[8])
    print()

def wolne_pola(plansza):
    return [i for i in range(9) if plansza[i] == " "]

def sprawdz_wygrana(plansza, gracz):
    wygrane_uklady = [
        (0,1,2), (3,4,5), (6,7,8),
        (0,3,6), (1,4,7), (2,5,8),
        (0,4,8), (2,4,6)
    ]
    return any(plansza[a] == plansza[b] == plansza[c] == gracz for a,b,c in wygrane_uklady)

def remis(plansza):
    return " " not in plansza

# Algorytm Alfa-Beta
def alfa_beta(plansza, glebokosc, alfa, beta, maksymalizuj):
    if sprawdz_wygrana(plansza, "X"): # Wygrana komputera
        return 1
    if sprawdz_wygrana(plansza, "O"): # Wygrana gracza
        return -1
    if remis(plansza):
        return 0

    if maksymalizuj:
        najlepszy = -math.inf
        for pole in wolne_pola(plansza):                                   # sprawdzamy wszystkie wolne pola
            plansza[pole] = "X"                                            # komputer wykonuje ruch
            wartosc = alfa_beta(plansza, glebokosc + 1, alfa, beta, False)
            plansza[pole] = " "                                            # cofamy ruch
            najlepszy = max(najlepszy, wartosc)                            # wybieramy najlepszy wynik
            alfa = max(alfa, wartosc)
            if beta <= alfa:
                break
        return najlepszy
    else:
        najlepszy = math.inf                                              # zaczynamy od najlepszej możliwej wartości
        for pole in wolne_pola(plansza):
            plansza[pole] = "O"                                           # gracz wykonuje ruch
            wartosc = alfa_beta(plansza, glebokosc + 1, alfa, beta, True)
            plansza[pole] = " "                                           # cofamy ruch
            najlepszy = min(najlepszy, wartosc)                           # Wybieramy najgorszy wynik dla komputera
            beta = min(beta, wartosc)
            if beta <= alfa:
                break
        return najlepszy

def ruch_komputera(plansza):
    najlepsza_wartosc = -math.inf                # najlepszy wynik dla komputera i to pole
    najlepszy_ruch = None

    # Sprawdzamy każde wolne pole, aby znaleźć ruch o najwyższej ocenie
    for pole in wolne_pola(plansza):
        plansza[pole] = "X" 
        wartosc = alfa_beta(plansza, 0, -math.inf, math.inf, False)
        plansza[pole] = " "
        # Jeśli ten ruch prowadzi do lepszego wyniku niż poprzednie, zapamiętujemy go
        if wartosc > najlepsza_wartosc:
            najlepsza_wartosc = wartosc
            najtesty_ruch = pole
            najlepszy_ruch = pole

    return najlepszy_ruch

# Pętla gry
def gra():
    plansza = [" "] * 9
    print("Wybierz ruch od 1 do 9")

    while True:
        wyswietl_plansze(plansza)

        try:
            ruch = int(input("Wybierz ruch (1-9): ")) - 1
            if ruch not in range(9) or plansza[ruch] != " ":
                print("Niepoprawny ruch")
                continue
        except ValueError:
            print("Podaj liczbę!")
            continue
            
        plansza[ruch] = "O"

        if sprawdz_wygrana(plansza, "O"):
            wyswietl_plansze(plansza)
            print("Wygrana")
            break
        if remis(plansza):
            wyswietl_plansze(plansza)
            print("Remis!")
            break

        # Ruch komputera 
        r_kompa = ruch_komputera(plansza)
        if r_kompa is not None:
            plansza[r_kompa] = "X"

        if sprawdz_wygrana(plansza, "X"):
            wyswietl_plansze(plansza)
            print("Komputer wygrał!")
            break
        if remis(plansza):
            wyswietl_plansze(plansza)
            print("Remis!")
            break

if __name__ == "__main__":
    gra()