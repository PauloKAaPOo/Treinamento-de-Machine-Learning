"""
Funções de avaliação usadas nos Passos 7, 8 e 11: números no terminal e gráficos em graficos/.
"""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, roc_curve,
                             classification_report, f1_score, precision_score,
                             recall_score, roc_auc_score)

from constantes import GRAFICOS


def avaliar(nome, modelo, X_treino, y_treino, X_teste, y_teste, prefixo,
            rotulos=("Não recebeu", "Recebeu")):
    """rotulos = nomes da classe 0 e da classe 1, usados no relatório e nos gráficos."""
    prob_teste = modelo.predict_proba(X_teste)[:, 1]
    pred_teste = modelo.predict(X_teste)
    pred_treino = modelo.predict(X_treino)

    metricas = {
        "acurácia treino": accuracy_score(y_treino, pred_treino),
        "acurácia teste": accuracy_score(y_teste, pred_teste),
        "precisão": precision_score(y_teste, pred_teste),
        "recall": recall_score(y_teste, pred_teste),
        f"recall '{rotulos[0].lower()}'": recall_score(y_teste, pred_teste, pos_label=0),
        "f1": f1_score(y_teste, pred_teste),
        "roc_auc": roc_auc_score(y_teste, prob_teste),
    }
    print(f"\n===== {nome} =====")
    for chave, valor in metricas.items():
        print(f"{chave:22s} {valor:.3f}")
    print(f"\nRelatório por classe (0 = {rotulos[0].lower()}, 1 = {rotulos[1].lower()}):")
    print(classification_report(y_teste, pred_teste, target_names=list(rotulos)))

    # Gráfico 1: matriz de confusão
    ConfusionMatrixDisplay.from_predictions(y_teste, pred_teste, display_labels=list(rotulos),
                                            cmap="Reds", colorbar=False)
    plt.title(f"Matriz de confusão - {nome}")
    plt.tight_layout(); plt.savefig(GRAFICOS / f"{prefixo}_matriz_confusao.png", dpi=120); plt.close()

    # Gráfico 2: curva ROC
    fpr, tpr, _ = roc_curve(y_teste, prob_teste)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="#A4161A", label=f"{nome} (AUC = {metricas['roc_auc']:.2f})")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Chute (AUC = 0,50)")
    plt.xlabel("Taxa de falsos positivos"); plt.ylabel("Taxa de verdadeiros positivos")
    plt.legend(); plt.title(f"Curva ROC - {nome}")
    plt.tight_layout(); plt.savefig(GRAFICOS / f"{prefixo}_curva_roc.png", dpi=120); plt.close()

    # Gráfico 3: o que mais pesou na decisão (as 12 maiores)
    #   - modelos de árvore (Random Forest) têm "feature_importances_": quanto cada coluna foi usada;
    #   - a Regressão Logística tem "coef_": o PESO de cada coluna, com sinal (+ ajuda, - atrapalha).
    nomes = [n.split("__", 1)[1] for n in modelo.named_steps["preparo"].get_feature_names_out()]  # tira "num__"...
    estimador = modelo.named_steps["modelo"]
    if hasattr(estimador, "feature_importances_"):
        valores, titulo, rotulo_x = estimador.feature_importances_, "O que mais pesou na decisão", "Importância"
    else:
        valores, titulo, rotulo_x = estimador.coef_[0], "Peso de cada feature", "Peso (verde ajuda, vermelho atrapalha)"
    pesos = pd.Series(valores, index=nomes)
    top = pesos.loc[pesos.abs().sort_values().tail(12).index]
    plt.figure(figsize=(8, 5))
    plt.barh(top.index, top.values, color=["#A4161A" if v < 0 else "#1F5A3E" for v in top.values])
    plt.axvline(0, color="gray", linewidth=0.8)
    plt.title(f"{titulo} - {nome}")
    plt.xlabel(rotulo_x)
    plt.tight_layout(); plt.savefig(GRAFICOS / f"{prefixo}_importancia.png", dpi=120); plt.close()

    return metricas