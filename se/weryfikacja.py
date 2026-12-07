"""Weryfikacja bazy wiedzy (odpowiednik programu Cake z pakietu SPHINX) — spotkanie 3.
Uruchom: python se/weryfikacja.py wiedza/kawa_z_bledami.json
"""
import sys
from pathlib import Path

from silnik import OPERATORY, wczytaj_baze


def weryfikuj(baza):
    """Zwraca listę (poziom, komunikat); poziom to 'BŁĄD' albo 'UWAGA'."""
    raport = []
    atrybuty = baza["atrybuty"]
    reguly = baza["reguly"]

    # Test 1: powtórzone identyfikatory reguł
    ids = [r["id"] for r in reguly]
    for id_ in sorted({i for i in ids if ids.count(i) > 1}):
        raport.append(("BŁĄD", f"Powtórzony identyfikator reguły {id_}"))

    # Test 2: niezadeklarowane atrybuty i nieznane operatory w warunkach
    for r in reguly:
        for atr, op, wart in r["jesli"]:
            if atr not in atrybuty:
                raport.append(("BŁĄD", f"{r['id']}: niezadeklarowany atrybut '{atr}'"))
            if op not in OPERATORY:
                raport.append(("BŁĄD", f"{r['id']}: nieznany operator '{op}'"))

    # TODO 3: wartości spoza dziedziny
    for r in reguly:
        for atr, op, wart in r["jesli"]:
            if atr in atrybuty and op in ("==", "!=") and "wartosci" in atrybuty[atr]:
                if wart not in atrybuty[atr]["wartosci"]:
                    raport.append(("BŁĄD", f"{r['id']}: wartość '{wart}' spoza dziedziny '{atr}'"))

    # TODO 4: nieużywane atrybuty wejściowe oraz nieużywane wartości atrybutów typu "wybor"
    uzyte_atrybuty = {atr for r in reguly for atr, _, _ in r["jesli"]}
    uzyte_wartosci = {(atr, wart) for r in reguly for atr, _, wart in r["jesli"]}

    for nazwa, opis in atrybuty.items():
        if opis.get("typ") != "wniosek" and nazwa not in uzyte_atrybuty:
            raport.append(("UWAGA", f"Atrybut '{nazwa}' nie jest używany w żadnej regule"))
        if opis.get("typ") == "wybor":
            for wart in opis.get("wartosci", []):
                if (nazwa, wart) not in uzyte_wartosci:
                    raport.append(("UWAGA", f"Wartość '{wart}' atrybutu '{nazwa}' nieużywana"))

    # TODO 5: warunek niemożliwy do spełnienia
    wytwarzane = {tuple(r["to"]) for r in reguly}
    for r in reguly:
        for atr, op, wart in r["jesli"]:
            if atr in atrybuty and atrybuty[atr].get("typ") == "wniosek" and op == "==":
                if (atr, wart) not in wytwarzane:
                    raport.append(("BŁĄD", f"{r['id']}: warunek {atr} == '{wart}' nigdy niespełniony"))

    # TODO 6: porównanie par reguł (duplikat, sprzeczność, pochłanianie)
    for i in range(len(reguly)):
        for j in range(i + 1, len(reguly)):
            r1, r2 = reguly[i], reguly[j]
            wa = {tuple(w) for w in r1["jesli"]}
            wb = {tuple(w) for w in r2["jesli"]}
            to1, to2 = tuple(r1["to"]), tuple(r2["to"])

            if wa == wb:
                if to1 == to2:
                    raport.append(("UWAGA", f"{r1['id']} i {r2['id']} są identyczne (duplikat)"))
                elif to1[0] == to2[0] and to1[1] != to2[1]:
                    raport.append(("BŁĄD", f"{r1['id']} i {r2['id']} są sprzeczne: te same warunki"))
            elif to1 == to2:
                if wa < wb:
                    raport.append(("UWAGA", f"{r2['id']} jest pochłaniana przez {r1['id']} (zbędna)"))
                elif wb < wa:
                    raport.append(("UWAGA", f"{r1['id']} jest pochłaniana przez {r2['id']} (zbędna)"))

    # TODO 7: cel główny musi być wnioskiem co najmniej jednej reguły
    cel = baza["cel"]
    if not any(r["to"][0] == cel for r in reguly):
        raport.append(("BŁĄD", f"Cel główny '{cel}' nie jest wnioskiem żadnej reguły"))

    return raport


if __name__ == "__main__":
    plik = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent.parent / "wiedza" / "kawa.json"
    wyniki = weryfikuj(wczytaj_baze(plik))
    if not wyniki:
        print("Baza wiedzy nie zawiera wykrytych problemów.")
    for poziom, komunikat in wyniki:
        print(f"[{poziom}] {komunikat}")
    print(f"\nZnaleziono: {len(wyniki)} (w kawa_z_bledami.json jest 10 problemów do wykrycia)")