import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


#LOAD DAT
missing = pd.read_csv("pca_1_missing.csv")
#VYHODENIE NEPOTREBNYCH STLPCOV
numeric = missing.drop(columns=["id", "operating_mode"])
#DOPLNENIE CHYBAJUCICH HODNOT
imputed = numeric.fillna(numeric.mean())


#STANDARDIZACIA
scaler = StandardScaler()
standardized = pd.DataFrame(
    scaler.fit_transform(imputed),
    columns=imputed.columns,
    index=imputed.index,
)

#fitnutie standardizovanych dat PCA
pca = PCA()
pca.fit(standardized)

#zoradenie podla variability
explained = pd.DataFrame({
    "komponent": range(1, len(pca.explained_variance_ratio_) + 1),
    "variabilita": pca.explained_variance_ratio_,
    "kumulativna_variabilita": pca.explained_variance_ratio_.cumsum(),
})

#maska chybajucich hodnot
missing_mask = numeric.isna()
if not missing_mask.to_numpy().any():
    raise ValueError("V datach nie su ziadne chybajuce hodnoty.")

#nastavenie PCA s 5 komponentami a inicializacia premennych pre iterativne doplnenie
comps = 5
pca_5 = PCA(n_components=comps)
current = standardized.copy()
max_iterations = 3000
tolerance = 0.00001


#iterativne doplnenie chybajucich hodnot pomocou PCA
for iteration in range(1, max_iterations + 1):
    components = pca_5.fit_transform(current)
    reconstructed = pd.DataFrame(
        pca_5.inverse_transform(components),
        columns=current.columns,
        index=current.index,
    )
    change = (reconstructed - current).where(missing_mask)
    rms_change = np.sqrt(change.pow(2).stack().mean())
    current = current.where(~missing_mask, reconstructed)
    if rms_change < tolerance:
        break
else:
    print(f"Upozornenie: PCA nekonvergovala po {max_iterations} iteraciach.")

#obnovenie dat do povodneho rozsahu a doplnenie chybajucich hodnot
restored = pd.DataFrame(
    scaler.inverse_transform(current),
    columns=numeric.columns,
    index=numeric.index,
)
pca_imputed = numeric.where(~missing_mask, restored)

#kontrola referencnych dat a porovnanie s dostupnymi meraniami
complete = pd.read_csv("pca_1_complete.csv")
if not complete.columns.equals(missing.columns) or not complete["id"].equals(missing["id"]):
    raise ValueError("Referencne data nemaju rovnake stlpce a poradie ID.")

if not missing["id"].is_unique or complete[numeric.columns].isna().any().any():
    raise ValueError("ID musia byt jedinecne a referencne merania uplne.")

reference = complete[numeric.columns]

if not np.allclose(
    numeric.to_numpy()[~missing_mask.to_numpy()],
    reference.to_numpy()[~missing_mask.to_numpy()],
):
    raise ValueError("Dostupne merania sa nezhoduju s referencnymi datami.")

observed_std = numeric.std(ddof=0)

if (observed_std <= 0).any() or observed_std.isna().any():
    raise ValueError("Kazdy senzor musi mat pozorovane hodnoty s nenulovym rozptylom.")

#porovnanie odhadovanych hodnot s referencnymi datami
comparison = pd.DataFrame(index=numeric.columns)
for name, estimate in [("priemer", imputed), (f"pca_{comps}", pca_imputed)]:
    errors = (estimate - reference).where(missing_mask)
    comparison[f"{name}_RMSE"] = np.sqrt(errors.pow(2).mean())
    comparison[f"{name}_MAE"] = errors.abs().mean()
    normalized_errors = errors / observed_std
    print(f"Normalizovane RMSE ({name}): {np.sqrt(normalized_errors.pow(2).stack().mean()):.4f}")

result = missing.copy()
result[numeric.columns] = pca_imputed
result.to_csv("pca_1_imputed.csv", index=False)

print("Pocet chybajucich hodnot pred:", numeric.isna().sum().sum())
print("Pocet chybajucich hodnot po PCA:", pca_imputed.isna().sum().sum())
print("\nVysvetlena variabilita PCA:")
print(explained.to_string(index=False))
print(f"\nPCA iteracii: {iteration}, posledna zmena: {rms_change:.6f}")
print("\nChyby na chybajucich hodnotach podla senzora:")
print(comparison.to_string())
print("\nDoplnene data: pca_1_imputed.csv")