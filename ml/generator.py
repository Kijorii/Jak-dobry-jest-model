import itertools
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "se"))
from silnik import wczytaj_baze, wnioskuj_w_przod  # noqa: E402

SEED = 42
PLIK_BAZY = ROOT / "wiedza" / "moja_dziedzina.json"
KATALOG_ML = Path(__file__).parent


def main():
    baza = wczytaj_baze(PLIK_BAZY)
    cel = baza["cel"]
    atrybuty = baza["atrybuty"]
    wejscia = [n for n, opis in atrybuty.items() if opis["typ"] != "wniosek"]

    domeny = []
    for nazwa in wejscia:
        if atrybuty[nazwa]["typ"] == "liczba":
            lo, hi = atrybuty[nazwa]["zakres"]
            domeny.append(list(range(lo, hi + 1)))
        else:
            domeny.append(atrybuty[nazwa]["wartosci"])

    wiersze = []
    luki = []
    for sample_id, kombinacja in enumerate(itertools.product(*domeny)):
        x = dict(zip(wejscia, kombinacja))
        fakty, _ = wnioskuj_w_przod(baza, x)
        decyzja = fakty.get(cel)
        if decyzja is None:
            luki.append({"sample_id": sample_id, **x})
            continue
        wiersze.append({
            "sample_id": sample_id,
            **x,
            cel: decyzja,
            "label_source": "rule_engine",
        })

    df = pd.DataFrame(wiersze)
    df.to_csv(KATALOG_ML / "dane.csv", index=False, encoding="utf-8")

    (KATALOG_ML / "luki.json").write_text(
        json.dumps({"liczba_luk": len(luki), "przypadki": luki}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    grupy = df[wejscia].astype(str).agg("|".join, axis=1)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(sgkf.split(df[wejscia], df[cel], groups=grupy))

    podzial = {
        "metoda": "StratifiedGroupKFold(n_splits=5, shuffle=True)",
        "random_state": SEED,
        "liczba_trening": int(len(train_idx)),
        "liczba_test": int(len(test_idx)),
        "train_sample_ids": df.iloc[train_idx]["sample_id"].tolist(),
        "test_sample_ids": df.iloc[test_idx]["sample_id"].tolist(),
    }
    (KATALOG_ML / "podzial.json").write_text(
        json.dumps(podzial, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    slownik = {
        "zrodlo_bazy": "wiedza/moja_dziedzina.json",
        "strategia_probkowania": "pelny_iloczyn_kartezjanski_dziedzin",
        "random_state": SEED,
        "szum_etykiet": 0.0,
        "liczba_kombinacji_calkowita": len(wiersze) + len(luki),
        "liczba_przypadkow_poprawnych": len(wiersze),
        "liczba_luk": len(luki),
        "kolumny": {
            "sample_id": {"rola": "identyfikator_techniczny", "do_X": False},
            **{
                n: {
                    "rola": "cecha_wejsciowa_X",
                    "do_X": True,
                    "typ": atrybuty[n]["typ"],
                    "dziedzina": atrybuty[n].get("zakres") or atrybuty[n].get("wartosci"),
                }
                for n in wejscia
            },
            cel: {"rola": "etykieta_y", "do_X": False, "liczba_klas": int(df[cel].nunique())},
            "label_source": {"rola": "metadane_zrodlo_etykiety", "do_X": False},
        },
        "rozklad_klas": df[cel].value_counts().to_dict(),
    }
    (KATALOG_ML / "slownik_danych.json").write_text(
        json.dumps(slownik, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Zapisano {len(df)} przypadków do ml/dane.csv (luk: {len(luki)} -> ml/luki.json).")
    print(f"Podział (ml/podzial.json): trening={len(train_idx)}, test={len(test_idx)}.")
    print(f"Klasy w treningu: {df.iloc[train_idx][cel].nunique()}, w teście: {df.iloc[test_idx][cel].nunique()}.")


if __name__ == "__main__":
    main()