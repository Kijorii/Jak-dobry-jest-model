import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

KATALOG_ML = Path(__file__).parent
SEED = 42
MAX_DEPTH = 4  

CECHY_SYMB = ["klimat", "mechanika", "walka"]
CECHY_LICZB = ["sredni_wiek"]
CECHY_X = CECHY_SYMB + CECHY_LICZB
CEL = "system"


def main():
    df = pd.read_csv(KATALOG_ML / "dane.csv")
    podzial = json.loads((KATALOG_ML / "podzial.json").read_text(encoding="utf-8"))

    df_train = df[df["sample_id"].isin(podzial["train_sample_ids"])]
    X_train = df_train[CECHY_X]
    y_train = df_train[CEL]

    kodowanie = ColumnTransformer(
        [("sym", OneHotEncoder(handle_unknown="ignore"), CECHY_SYMB)],
        remainder="passthrough",
    )

    model = Pipeline([
        ("kod", kodowanie),
        ("drzewo", DecisionTreeClassifier(max_depth=MAX_DEPTH, random_state=SEED)),
    ])

    model.fit(X_train, y_train)

    drzewo = model.named_steps["drzewo"]
    nazwy_cech = list(model.named_steps["kod"].get_feature_names_out())
    zgodnosc_trening = model.score(X_train, y_train)

    reguly_txt = export_text(drzewo, feature_names=nazwy_cech)
    (KATALOG_ML / "drzewo_reguly.txt").write_text(reguly_txt, encoding="utf-8")

    print(f"Drzewo CART (max_depth={MAX_DEPTH}) | liście: {drzewo.get_n_leaves()} | zgodność na treningu: {zgodnosc_trening:.4f}")
    print("\n=== Reguły drzewa (export_text) ===")
    print(reguly_txt)

    # rysunek drzewa
    plt.figure(figsize=(22, 10))
    plot_tree(
        drzewo,
        feature_names=nazwy_cech,
        class_names=list(drzewo.classes_),
        filled=True,
        rounded=True,
        fontsize=8,
    )
    plt.title(f"Drzewo decyzyjne CART (max_depth={MAX_DEPTH}, zbiór treningowy: {len(df_train)} przypadków)")
    plt.tight_layout()
    plt.savefig(KATALOG_ML / "drzewo.png", dpi=180)
    plt.close()
    print("Zapisano reguły do ml/drzewo_reguly.txt oraz rysunek do ml/drzewo.png.")


if __name__ == "__main__":
    main()