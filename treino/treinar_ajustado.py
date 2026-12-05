"""
Passo 8 - Modelo de RISCO (Random Forest) já CONFIGURADO, comparado com o modelo base.

Por que o risco continua com Random Forest?
  Na comparação com Regressão Logística e XGBoost, foi o melhor nas métricas que importam
  (ROC-AUC 0,748 e acurácia balanceada 0,695). Ele aprende "degraus" (ex.: depois de 45 dias
  de espera a chance muda) e lida bem com os dados sujos.

Por que "já configurado"?
  Os parâmetros abaixo foram encontrados por uma busca (GridSearchCV) com 96 combinações.
  Como o resultado não muda de uma execução para outra, eles ficam fixos: o treino leva
  segundos em vez de minutos. Para refazer a busca (ex.: com dados reais), mude
  BUSCAR_PARAMETROS para True.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # deixa as pastas do projeto importáveis

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from constantes import GRAFICOS, MODELO_RISCO
from preparar import carregar_e_dividir, montar_preprocessador
from treino.avaliar import avaliar

BUSCAR_PARAMETROS = False      # True = refaz a busca de parâmetros (demora alguns minutos)

# Parâmetros escolhidos pela busca, e o porquê de cada um no nosso cenário
PARAMETROS = {
    "n_estimators": 400,          # 400 árvores votando: resultado mais estável
    "max_depth": 5,               # no máximo 5 perguntas seguidas: impede a "decoreba" (overfitting)
    "min_samples_leaf": 5,        # cada resposta final precisa de pelo menos 5 crianças
    "max_features": "sqrt",       # cada pergunta olha só uma parte das colunas: árvores mais diferentes
    "class_weight": "balanced",   # dá mais peso à classe menor ("não recebeu")
}

X_treino, X_teste, y_treino, y_teste = carregar_e_dividir()
validacao = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)   # validação cruzada SÓ no treino

# 1. Modelo base (sem parâmetros), para comparar lado a lado
base = Pipeline([("preparo", montar_preprocessador()), ("modelo", RandomForestClassifier(random_state=42))])
base.fit(X_treino, y_treino)
metricas_base = avaliar("Modelo base", base, X_treino, y_treino, X_teste, y_teste, prefixo="07_base")

# 2. Modelo configurado
if BUSCAR_PARAMETROS:
    grade = {
        "modelo__n_estimators": [200, 400],
        "modelo__max_depth": [3, 5, 8, None],
        "modelo__min_samples_leaf": [1, 5, 10],
        "modelo__max_features": ["sqrt", 0.5],
        "modelo__class_weight": [None, "balanced"],
    }
    pipeline = Pipeline([("preparo", montar_preprocessador()), ("modelo", RandomForestClassifier(random_state=42))])
    busca = GridSearchCV(pipeline, grade, cv=validacao, scoring="balanced_accuracy", n_jobs=-1)
    busca.fit(X_treino, y_treino)
    PARAMETROS = {chave.replace("modelo__", ""): valor for chave, valor in busca.best_params_.items()}
    print("\nMelhores parâmetros encontrados pela busca:", PARAMETROS)

ajustado = Pipeline([("preparo", montar_preprocessador()),
                     ("modelo", RandomForestClassifier(random_state=42, **PARAMETROS))])
ajustado.fit(X_treino, y_treino)

notas_cv = cross_val_score(ajustado, X_treino, y_treino, cv=validacao, scoring="balanced_accuracy")
print(f"\nParâmetros usados: {PARAMETROS}")
print(f"Acurácia balanceada na validação cruzada (5 rodadas): {notas_cv.mean():.3f} ± {notas_cv.std():.3f}")

metricas_ajustado = avaliar("Modelo configurado", ajustado, X_treino, y_treino, X_teste, y_teste,
                            prefixo="08_ajustado")

# 3. Gráfico comparando os dois modelos
comparacao = pd.DataFrame({"Base": metricas_base, "Configurado": metricas_ajustado})
print("\nComparação:")
print(comparacao.round(3))
comparacao.plot.bar(figsize=(9, 4), color=["#C9A24A", "#1F5A3E"], rot=0)
plt.title("Modelo de risco (Random Forest): base x configurado")
plt.ylim(0, 1.05)
plt.tight_layout(); plt.savefig(GRAFICOS / "08_comparacao.png", dpi=120); plt.close()

joblib.dump(ajustado, MODELO_RISCO)
print("\nModelo salvo em modelos/modelo_chance_presente.joblib")