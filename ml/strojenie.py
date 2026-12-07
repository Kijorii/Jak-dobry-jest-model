import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

KATALOG_ML = Path(__file__).parent
SEED = 42

CECHY_SYMB = ["klimat", "mechanika", "walka"]
CECHY_LICZB = ["sredni_wiek"]
CECHY_X = CECHY_SYMB + CECHY_LICZB
CEL = "system"
KLASA_ROC = "Hunter_The_Reckoning_5e""""Strojenie drzewa decyzyjnego (GridSearchCV), raport out-of-fold, ROC i zamrożenie modelu (Zadanie Z5).
Uruchom z katalogu głównego repozytorium:
    python ml/strojenie.py
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

KATALOG_ML = Path(__file__).parent
SEED = 42

CECHY_SYMB = ["klimat", "mechanika", "walka"]
CECHY_LICZB = ["sredni_wiek"]
CECHY_X = CECHY_SYMB + CECHY_LICZB
CEL = "system"
KLASA_ROC = "Hunter_The_Reckoning_5e"


def main():
    df = pd.read_csv(KATALOG_ML / "dane.csv")
    podzial = json.loads((KATALOG_ML / "podzial.json").read_text(encoding="utf-8"))

    df_train = df[df["sample_id"].isin(podzial["train_sample_ids"])].reset_index(drop=True)
    X_train = df_train[CECHY_X]
    y_train = df_train[CEL]
    grupy_train = df_train[CECHY_X].astype(str).agg("|".join, axis=1)

    kodowanie = ColumnTransformer(
        [("sym", OneHotEncoder(handle_unknown="ignore"), CECHY_SYMB)],
        remainder="passthrough",
    )
    model = Pipeline([
        ("kod", kodowanie),
        ("drzewo", DecisionTreeClassifier(random_state=SEED)),
    ])

    siatka = {
        "drzewo__max_depth": [2, 3, 4, 5, 6, 8, None],
        "drzewo__min_samples_leaf": [1, 3, 5],
    }
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

    szukaj = GridSearchCV(
        model,
        siatka,
        scoring="f1_macro",
        cv=cv,
        return_train_score=True,
    )
    szukaj.fit(X_train, y_train, groups=grupy_train)

    wyniki_cv = pd.DataFrame({
        "max_depth": [
            "None" if v is None else str(v)
            for v in szukaj.cv_results_["param_drzewo__max_depth"]
        ],
        "min_samples_leaf": szukaj.cv_results_["param_drzewo__min_samples_leaf"],
        "train_macro_f1": np.round(szukaj.cv_results_["mean_train_score"], 4),
        "cv_macro_f1_mean": np.round(szukaj.cv_results_["mean_test_score"], 4),
        "cv_macro_f1_std": np.round(szukaj.cv_results_["std_test_score"], 4),
    })
    wyniki_cv.to_csv(KATALOG_ML / "wyniki_cv.csv", index=False, encoding="utf-8")

    najlepszy = szukaj.best_estimator_
    drzewo = najlepszy.named_steps["drzewo"]
    klasy = list(najlepszy.classes_)

    print("=== Najlepszy model (GridSearchCV, scoring=f1_macro) ===")
    print("Parametry:", szukaj.best_params_)
    print(f"CV macro-F1: {szukaj.best_score_:.4f} | Liście: {drzewo.get_n_leaves()}")

    podzbior = wyniki_cv[wyniki_cv["min_samples_leaf"] == 1].copy()
    etykiety_x = [d if d != "None" else "bez limitu" for d in podzbior["max_depth"]]

    plt.figure(figsize=(8, 4.5))
    plt.plot(etykiety_x, podzbior["train_macro_f1"], marker="o", label="trening")
    plt.plot(etykiety_x, podzbior["cv_macro_f1_mean"], marker="s", label="walidacja (CV)")
    plt.fill_between(
        etykiety_x,
        podzbior["cv_macro_f1_mean"] - podzbior["cv_macro_f1_std"],
        podzbior["cv_macro_f1_mean"] + podzbior["cv_macro_f1_std"],
        alpha=0.15,
    )
    plt.xlabel("max_depth (min_samples_leaf = 1)")
    plt.ylabel("macro-F1")
    plt.title("Głębokość drzewa a wynik walidacji krzyżowej (5-fold StratifiedGroupKFold)")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(KATALOG_ML / "wykres_glebokosci.png", dpi=180)
    plt.close()

    y_oof = cross_val_predict(najlepszy, X_train, y_train, cv=cv, groups=grupy_train)
    y_proba_oof = cross_val_predict(
        najlepszy, X_train, y_train, cv=cv, groups=grupy_train, method="predict_proba"
    )

    acc = accuracy_score(y_train, y_oof)
    macro_f1 = f1_score(y_train, y_oof, average="macro")
    bal_acc = balanced_accuracy_score(y_train, y_oof)
    cm = confusion_matrix(y_train, y_oof, labels=klasy)

    print(f"\n=== Metryki out-of-fold (trening, n={len(y_train)}) ===")
    print(f"Accuracy:          {acc:.4f}")
    print(f"Macro-F1:          {macro_f1:.4f}")
    print(f"Balanced accuracy: {bal_acc:.4f}")
    print("\n=== Raport klasyfikacji (OOF) ===")
    print(classification_report(y_train, y_oof, digits=3))

    fig, ax = plt.subplots(figsize=(11, 9))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=klasy)
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    ax.set_title("Macierz pomyłek out-of-fold (wiersze: prawda, kolumny: predykcja)")
    plt.tight_layout()
    plt.savefig(KATALOG_ML / "macierz_pomylek.png", dpi=180)
    plt.close()

    idx_klasy = klasy.index(KLASA_ROC)
    y_bin = (y_train == KLASA_ROC).astype(int)
    support_klasy = int(y_bin.sum())
    fpr, tpr, _ = roc_curve(y_bin, y_proba_oof[:, idx_klasy])
    auc_klasy = roc_auc_score(y_bin, y_proba_oof[:, idx_klasy])

    plt.figure(figsize=(6.5, 5))
    plt.plot(fpr, tpr, lw=2, label=f"ROC {KLASA_ROC} (OvR), AUC = {auc_klasy:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="losowy model (AUC = 0.5)")
    plt.xlabel("Odsetek fałszywych alarmów (FPR)")
    plt.ylabel("Czułość (TPR)")
    plt.title(f"Krzywa ROC OvR: {KLASA_ROC} (CV out-of-fold, support={support_klasy})")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(KATALOG_ML / "roc_ovr.png", dpi=180)
    plt.close()

    joblib.dump(najlepszy, KATALOG_ML / "model.joblib")
    (KATALOG_ML / "klasy.json").write_text(
        json.dumps({"klasy": klasy, "best_params": szukaj.best_params_}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (KATALOG_ML / "raport_oof.json").write_text(
        json.dumps(
            {
                "zbior": "trening (CV out-of-fold, 5-fold StratifiedGroupKFold)",
                "liczba_przypadkow": int(len(y_train)),
                "best_params": szukaj.best_params_,
                "cv_macro_f1": round(float(szukaj.best_score_), 4),
                "oof_accuracy": round(float(acc), 4),
                "oof_macro_f1": round(float(macro_f1), 4),
                "oof_balanced_accuracy": round(float(bal_acc), 4),
                "roc_ovr": {
                    "klasa_dodatnia": KLASA_ROC,
                    "strategia": "one-vs-rest",
                    "support": support_klasy,
                    "zbior": "CV out-of-fold",
                    "auc": round(float(auc_klasy), 4),
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nZapisano model (ml/model.joblib), klasy (ml/klasy.json), wyniki CV i wykresy.")


if __name__ == "__main__":
    main()


def main():
    df = pd.read_csv(KATALOG_ML / "dane.csv")
    podzial = json.loads((KATALOG_ML / "podzial.json").read_text(encoding="utf-8"))

    df_train = df[df["sample_id"].isin(podzial["train_sample_ids"])].reset_index(drop=True)
    X_train = df_train[CECHY_X]
    y_train = df_train[CEL]
    grupy_train = df_train[CECHY_X].astype(str).agg("|".join, axis=1)

    kodowanie = ColumnTransformer(
        [("sym", OneHotEncoder(handle_unknown="ignore"), CECHY_SYMB)],
        remainder="passthrough",
    )
    model = Pipeline([
        ("kod", kodowanie),
        ("drzewo", DecisionTreeClassifier(random_state=SEED)),
    ])

    siatka = {
        "drzewo__max_depth": [2, 3, 4, 5, 6, 8, None],
        "drzewo__min_samples_leaf": [1, 3, 5],
    }
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

    szukaj = GridSearchCV(
        model,
        siatka,
        scoring="f1_macro",
        cv=cv,
        return_train_score=True,
    )
    szukaj.fit(X_train, y_train, groups=grupy_train)

    wyniki_cv = pd.DataFrame({
        "max_depth": [
            "None" if v is None else str(v)
            for v in szukaj.cv_results_["param_drzewo__max_depth"]
        ],
        "min_samples_leaf": szukaj.cv_results_["param_drzewo__min_samples_leaf"],
        "train_macro_f1": np.round(szukaj.cv_results_["mean_train_score"], 4),
        "cv_macro_f1_mean": np.round(szukaj.cv_results_["mean_test_score"], 4),
        "cv_macro_f1_std": np.round(szukaj.cv_results_["std_test_score"], 4),
    })
    wyniki_cv.to_csv(KATALOG_ML / "wyniki_cv.csv", index=False, encoding="utf-8")

    najlepszy = szukaj.best_estimator_
    drzewo = najlepszy.named_steps["drzewo"]
    klasy = list(najlepszy.classes_)

    print("=== Najlepszy model (GridSearchCV, scoring=f1_macro) ===")
    print("Parametry:", szukaj.best_params_)
    print(f"CV macro-F1: {szukaj.best_score_:.4f} | Liście: {drzewo.get_n_leaves()}")

    podzbior = wyniki_cv[wyniki_cv["min_samples_leaf"] == 1].copy()
    etykiety_x = [d if d != "None" else "bez limitu" for d in podzbior["max_depth"]]

    plt.figure(figsize=(8, 4.5))
    plt.plot(etykiety_x, podzbior["train_macro_f1"], marker="o", label="trening")
    plt.plot(etykiety_x, podzbior["cv_macro_f1_mean"], marker="s", label="walidacja (CV)")
    plt.fill_between(
        etykiety_x,
        podzbior["cv_macro_f1_mean"] - podzbior["cv_macro_f1_std"],
        podzbior["cv_macro_f1_mean"] + podzbior["cv_macro_f1_std"],
        alpha=0.15,
    )
    plt.xlabel("max_depth (min_samples_leaf = 1)")
    plt.ylabel("macro-F1")
    plt.title("Głębokość drzewa a wynik walidacji krzyżowej (5-fold StratifiedGroupKFold)")
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(KATALOG_ML / "wykres_glebokosci.png", dpi=180)
    plt.close()

    y_oof = cross_val_predict(najlepszy, X_train, y_train, cv=cv, groups=grupy_train)
    y_proba_oof = cross_val_predict(
        najlepszy, X_train, y_train, cv=cv, groups=grupy_train, method="predict_proba"
    )

    acc = accuracy_score(y_train, y_oof)
    macro_f1 = f1_score(y_train, y_oof, average="macro")
    bal_acc = balanced_accuracy_score(y_train, y_oof)
    cm = confusion_matrix(y_train, y_oof, labels=klasy)

    print(f"\n=== Metryki out-of-fold (trening, n={len(y_train)}) ===")
    print(f"Accuracy:          {acc:.4f}")
    print(f"Macro-F1:          {macro_f1:.4f}")
    print(f"Balanced accuracy: {bal_acc:.4f}")
    print("\n=== Raport klasyfikacji (OOF) ===")
    print(classification_report(y_train, y_oof, digits=3))

    fig, ax = plt.subplots(figsize=(11, 9))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=klasy)
    disp.plot(ax=ax, xticks_rotation=45, cmap="Blues", colorbar=False)
    ax.set_title("Macierz pomyłek out-of-fold (wiersze: prawda, kolumny: predykcja)")
    plt.tight_layout()
    plt.savefig(KATALOG_ML / "macierz_pomylek.png", dpi=180)
    plt.close()

    idx_klasy = klasy.index(KLASA_ROC)
    y_bin = (y_train == KLASA_ROC).astype(int)
    support_klasy = int(y_bin.sum())
    fpr, tpr, _ = roc_curve(y_bin, y_proba_oof[:, idx_klasy])
    auc_klasy = roc_auc_score(y_bin, y_proba_oof[:, idx_klasy])

    plt.figure(figsize=(6.5, 5))
    plt.plot(fpr, tpr, lw=2, label=f"ROC {KLASA_ROC} (OvR), AUC = {auc_klasy:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="losowy model (AUC = 0.5)")
    plt.xlabel("Odsetek fałszywych alarmów (FPR)")
    plt.ylabel("Czułość (TPR)")
    plt.title(f"Krzywa ROC OvR: {KLASA_ROC} (CV out-of-fold, support={support_klasy})")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(KATALOG_ML / "roc_ovr.png", dpi=180)
    plt.close()

    joblib.dump(najlepszy, KATALOG_ML / "model.joblib")
    (KATALOG_ML / "klasy.json").write_text(
        json.dumps({"klasy": klasy, "best_params": szukaj.best_params_}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (KATALOG_ML / "raport_oof.json").write_text(
        json.dumps(
            {
                "zbior": "trening (CV out-of-fold, 5-fold StratifiedGroupKFold)",
                "liczba_przypadkow": int(len(y_train)),
                "best_params": szukaj.best_params_,
                "cv_macro_f1": round(float(szukaj.best_score_), 4),
                "oof_accuracy": round(float(acc), 4),
                "oof_macro_f1": round(float(macro_f1), 4),
                "oof_balanced_accuracy": round(float(bal_acc), 4),
                "roc_ovr": {
                    "klasa_dodatnia": KLASA_ROC,
                    "strategia": "one-vs-rest",
                    "support": support_klasy,
                    "zbior": "CV out-of-fold",
                    "auc": round(float(auc_klasy), 4),
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nZapisano model (ml/model.joblib), klasy (ml/klasy.json), wyniki CV i wykresy.")


if __name__ == "__main__":
    main()