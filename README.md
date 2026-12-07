## Strojenie, walidacja krzyżowa i zamrożenie modelu (Zadanie Z5)

### Protokół oceny i dobór parametrów
Strojenie przeprowadzono wyłącznie na zbiorze treningowym (`1009` przypadków z `ml/podzial.json`) z użyciem `GridSearchCV` i 5-krotnej walidacji krzyżowej `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`. Zbiór testowy (`253` przypadki) pozostał zamknięty do zadania Z6. Jako główną metrykę wyboru przed strojeniem przyjęto **macro-F1**.

Przetestowano 21 ustawień (`max_depth ∈ {2, 3, 4, 5, 6, 8, None}` oraz `min_samples_leaf ∈ {1, 3, 5}`). Pełne wyniki zapisano w `ml/wyniki_cv.csv`.

### Uzasadnienie wyboru zamrożonego modelu (`ml/model.joblib`)
* **Wybrane parametry:** `max_depth = 6`, `min_samples_leaf = 1` (**19 liści**).
* **Wynik CV:** `macro-F1 = 0,9941 ± 0,0050` (trening `1,0000`).
* **Uzasadnienie:** ustawienia `max_depth = 6`, `8` oraz `None` (przy `min_samples_leaf = 1`) osiągnęły identyczny, najwyższy wynik walidacji krzyżowej. Zgodnie z zasadą wyboru prostszego modelu przy remisie wybrano `max_depth = 6`. Głębokości `2–4` wykazują wyraźne niedouczenie (`CV macro-F1` od `0,1788` do `0,7184`).

### Wyniki out-of-fold (zbiór treningowy, n = 1009)
* **Accuracy:** `0,9970`
* **Macro-F1:** `0,9932`
* **Balanced accuracy:** `0,9957`
* **ROC OvR:** klasa dodatnia `Hunter_The_Reckoning_5e`, strategia `one-vs-rest`, `support = 47`, zbiór `CV out-of-fold`, **`AUC = 1,0000`**.

### Uruchomienie strojenia
```bash
python ml/strojenie.py