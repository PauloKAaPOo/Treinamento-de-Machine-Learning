"""
Passo 11 - Treina o modelo de MATCH (padrinho x criança) com REGRESSÃO LOGÍSTICA.

Por que Logística (e não mais Random Forest)?
  Na comparação de modelos (pasta Comparacao_modelos) e no teste com os dados deste sistema,
  Random Forest, XGBoost e Logística empataram no match (ROC-AUC entre 0,75 e 0,76).
  Com desempenho igual, escolhemos a Logística por ser:
    - explicável: mostra o PESO de cada característica (gostos, filhos, bairro...);
    - leve: o arquivo do modelo tem poucos KB (o Random Forest tinha ~3 MB);
    - rápida: treina em menos de 1 segundo.

Compara dois modelos e salva o configurado em modelos/modelo_match.joblib:
  1. Logística BASE        : parâmetros padrão (sem compensar o desbalanceamento);
  2. Logística CONFIGURADA : class_weight="balanced" (só ~16% aceitam: cada "aceitou" vale mais).
     O C (força da regularização) ficou em 1: testamos 0,01 a 10 e o ROC-AUC quase não mudou.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # deixa as pastas do projeto importáveis

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from constantes import DADOS, GRAFICOS, MODELO_MATCH
from features_match import FEATURES_MATCH, calcular_features_match
from treino.avaliar import avaliar

ROTULOS = ("Recusou", "Aceitou")

pares = calcular_features_match(pd.read_csv(DADOS / "pares.csv"))
X = pares[FEATURES_MATCH]
y = pares["aceitou"]
grupos = pares["padrinho_id"]

# Divisão POR PADRINHO: o teste só tem padrinhos que o modelo nunca viu
divisao = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
idx_treino, idx_teste = next(divisao.split(X, y, groups=grupos))
X_treino, X_teste = X.iloc[idx_treino], X.iloc[idx_teste]
y_treino, y_teste = y.iloc[idx_treino], y.iloc[idx_teste]
print(f"Treino: {len(X_treino)} pares | Teste: {len(X_teste)} pares | aceites: {y.mean():.1%}")


def novo_pipeline(class_weight=None):
    """Vazio -> mediana; depois todas as colunas na mesma escala (a Logística precisa disso)."""
    preparo = ColumnTransformer([("num", SimpleImputer(strategy="median"), FEATURES_MATCH)])
    return Pipeline([
        ("preparo", preparo),
        ("escala", StandardScaler()),
        ("modelo", LogisticRegression(C=1.0, class_weight=class_weight, max_iter=1000)),
    ])


# 1. Modelo base: Logística com parâmetros padrão
base = novo_pipeline().fit(X_treino, y_treino)
metricas_base = avaliar("Match base", base, X_treino, y_treino, X_teste, y_teste,
                        prefixo="11_match_base", rotulos=ROTULOS)

# 2. Modelo configurado: compensa o desbalanceamento (só ~16% aceitam)
ajustado = novo_pipeline(class_weight="balanced").fit(X_treino, y_treino)
metricas_ajustado = avaliar("Match configurado", ajustado, X_treino, y_treino, X_teste, y_teste,
                            prefixo="11_match_ajustado", rotulos=ROTULOS)

# Conferência extra: validação cruzada POR PADRINHO (5 rodadas), só no treino
auc_cv = cross_val_score(novo_pipeline(class_weight="balanced"), X_treino, y_treino,
                         groups=grupos.iloc[idx_treino], cv=GroupKFold(n_splits=5), scoring="roc_auc")
print(f"\nROC-AUC na validação cruzada (5 rodadas): {auc_cv.mean():.3f} ± {auc_cv.std():.3f}")

# 3. Comparação base x configurado
comparacao = pd.DataFrame({"Base": metricas_base, "Configurado": metricas_ajustado})
print("\nComparação:")
print(comparacao.round(3))
comparacao.plot.bar(figsize=(9, 4), color=["#C9A24A", "#1F5A3E"], rot=0)
plt.title("Modelo de match (Regressão Logística): base x configurado")
plt.ylim(0, 1.05)
plt.tight_layout(); plt.savefig(GRAFICOS / "11_match_comparacao.png", dpi=120); plt.close()

# 4. O que o modelo aprendeu: o peso de cada característica
pesos = pd.Series(ajustado.named_steps["modelo"].coef_[0], index=FEATURES_MATCH).sort_values()
print("\nPeso de cada característica (+ aumenta a chance de aceitar, - diminui):")
print(pesos.round(2).to_string())

joblib.dump(ajustado, MODELO_MATCH)
print("\nModelo salvo em modelos/modelo_match.joblib")