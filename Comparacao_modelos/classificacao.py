"""
PASSO 3 - CLASSIFICAÇÃO: prever se o padrinho ACEITA (1) ou RECUSA (0) a cartinha.

Três modelos, do mais simples ao mais complexo:
  1. Regressão Logística : soma de pesos passada por uma curva em "S" -> probabilidade de 0 a 1
  2. SVM (SVC)           : procura a fronteira que melhor separa "aceitou" de "recusou"
  3. XGBoost             : várias árvores, cada nova árvore corrigindo os erros das anteriores

Rode com:  python classificacao.py
Gera:      imagens/classificacao_matrizes.png e imagens/classificacao_roc.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from preparar_dados import FEATURES, IMAGENS, TARGET_CLASSIFICACAO, carregar_e_dividir

# ----------------------------------------------------------------------
# 1. Dados (do Passo 1)
# ----------------------------------------------------------------------
treino, teste = carregar_e_dividir()
X_treino, y_treino = treino[FEATURES], treino[TARGET_CLASSIFICACAO]
X_teste, y_teste = teste[FEATURES], teste[TARGET_CLASSIFICACAO]

# Só ~28% aceitaram: as classes estão DESBALANCEADAS.
# Sem correção, os modelos aprendem que "chutar recusou" quase sempre acerta.
proporcao = (y_treino == 0).sum() / (y_treino == 1).sum()     # quantos "recusou" para cada "aceitou"
print(f"Recusou / aceitou no treino: {proporcao:.1f} para 1\n")

# ----------------------------------------------------------------------
# 2. Os três modelos
# ----------------------------------------------------------------------
# class_weight="balanced" e scale_pos_weight fazem cada "aceitou" valer mais no treino,
# para compensar que ele aparece menos.
modelos = {
    "Regressão Logística": make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
    "SVM (SVC)": make_pipeline(
        StandardScaler(), SVC(kernel="rbf", C=1, class_weight="balanced", random_state=42)),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                             scale_pos_weight=proporcao, random_state=42),
}


def pontuacao(modelo, X):
    """Nota contínua de 'quanto parece aceitou'. Usada na curva ROC e no Passo 4.
    A Logística e o XGBoost dão probabilidade; o SVM dá a distância até a fronteira."""
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1]
    return modelo.decision_function(X)


# ----------------------------------------------------------------------
# 3. Treinar e medir cada um
# ----------------------------------------------------------------------
resultados, previsoes, notas = {}, {}, {}
for nome, modelo in modelos.items():
    modelo.fit(X_treino, y_treino)
    previsoes[nome] = modelo.predict(X_teste)           # resposta final: 0 ou 1
    notas[nome] = pontuacao(modelo, X_teste)            # nota contínua (para a ROC)
    resultados[nome] = {
        "acurácia treino": accuracy_score(y_treino, modelo.predict(X_treino)),
        "acurácia teste": accuracy_score(y_teste, previsoes[nome]),
        "precisão": precision_score(y_teste, previsoes[nome]),   # dos que ele disse "aceita", quantos aceitaram
        "recall": recall_score(y_teste, previsoes[nome]),        # dos que aceitaram, quantos ele achou
        "F1": f1_score(y_teste, previsoes[nome]),                # equilíbrio entre precisão e recall
        "ROC-AUC": roc_auc_score(y_teste, notas[nome]),          # qualidade da ORDENAÇÃO (0,5 = chute)
    }

# Referência: "modelo" burro que sempre diz "recusou"
chute = np.zeros(len(y_teste), dtype=int)
resultados["Chute (sempre recusou)"] = {
    "acurácia treino": accuracy_score(y_treino, np.zeros(len(y_treino))),
    "acurácia teste": accuracy_score(y_teste, chute),
    "precisão": 0.0, "recall": 0.0, "F1": 0.0, "ROC-AUC": 0.5,
}

tabela = pd.DataFrame(resultados).T.round(3)
print("=== CLASSIFICAÇÃO: o padrinho vai aceitar? ===\n")
print(tabela.to_string())
melhor = tabela.drop(index="Chute (sempre recusou)")["ROC-AUC"].idxmax()
print(f"\nMelhor modelo (maior ROC-AUC): {melhor}")

# ----------------------------------------------------------------------
# 4. Gráficos
# ----------------------------------------------------------------------
# 4a. Matriz de confusão de cada modelo
fig, eixos = plt.subplots(1, 3, figsize=(14, 4))
for eixo, (nome, previsto) in zip(eixos, previsoes.items()):
    ConfusionMatrixDisplay.from_predictions(y_teste, previsto, display_labels=["Recusou", "Aceitou"],
                                            cmap="Greens", colorbar=False, ax=eixo)
    eixo.set_title(nome)
    eixo.set_xlabel("Previsto pelo modelo")
    eixo.set_ylabel("Real")
plt.tight_layout(); plt.savefig(IMAGENS / "classificacao_matrizes.png", dpi=120); plt.close()

# 4b. Curva ROC dos três juntos
plt.figure(figsize=(6, 5))
for (nome, nota), cor in zip(notas.items(), ["#C9A24A", "#A4161A", "#1F5A3E"]):
    fpr, tpr, _ = roc_curve(y_teste, nota)
    plt.plot(fpr, tpr, color=cor, label=f"{nome} (AUC = {tabela.loc[nome, 'ROC-AUC']:.2f})")
plt.plot([0, 1], [0, 1], "--", color="gray", label="Chute (AUC = 0,50)")
plt.xlabel("Falsos positivos (disse 'aceita' e recusou)")
plt.ylabel("Verdadeiros positivos (achou quem aceitou)")
plt.title("Curva ROC - classificação")
plt.legend(loc="lower right")
plt.tight_layout(); plt.savefig(IMAGENS / "classificacao_roc.png", dpi=120); plt.close()
print("\nGráficos salvos em imagens/classificacao_matrizes.png e imagens/classificacao_roc.png")