"""
PASSO 2 - REGRESSÃO: prever a COMPATIBILIDADE (0 a 100) de cada par padrinho x pedido.

Três modelos, do mais simples ao mais complexo:
  1. Regressão Linear : soma de pesos (compatibilidade = a*feature1 + b*feature2 + ...)
  2. SVM (SVR)        : procura uma curva que passe perto dos pontos, tolerando pequenos erros
  3. XGBoost          : várias árvores, cada nova árvore corrigindo os erros das anteriores

Rode com:  python regressao.py
Gera:      imagens/regressao_real_x_previsto.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from preparar_dados import FEATURES, IMAGENS, TARGET_REGRESSAO, carregar_e_dividir

# ----------------------------------------------------------------------
# 1. Dados (do Passo 1)
# ----------------------------------------------------------------------
treino, teste = carregar_e_dividir()
X_treino, y_treino = treino[FEATURES], treino[TARGET_REGRESSAO]
X_teste, y_teste = teste[FEATURES], teste[TARGET_REGRESSAO]

# ----------------------------------------------------------------------
# 2. Os três modelos
# ----------------------------------------------------------------------
# StandardScaler: deixa todas as colunas na mesma escala (média 0, desvio 1).
# A Linear e o SVM precisam disso; sem ele, 'valor_pedido' (até 528) "gritaria" mais
# alto que 'afinidade_gostos' (até 1) só por ter números maiores.
# make_pipeline junta as duas etapas: o scaler aprende a escala SÓ com o treino.
modelos = {
    "Regressão Linear": make_pipeline(StandardScaler(), LinearRegression()),
    "SVM (SVR)": make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10, epsilon=1)),
    # XGBoost não precisa de scaler: árvores só perguntam "valor > X?"
    "XGBoost": XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42),
}


# ----------------------------------------------------------------------
# 3. Treinar e medir cada um
# ----------------------------------------------------------------------
def metricas(y_real, y_previsto):
    return {
        "MAE": mean_absolute_error(y_real, y_previsto),               # erro médio, em pontos
        "RMSE": np.sqrt(mean_squared_error(y_real, y_previsto)),      # pune mais os erros grandes
        "R²": r2_score(y_real, y_previsto),                           # 1 = perfeito, 0 = chutar a média
    }


resultados, previsoes = {}, {}
for nome, modelo in modelos.items():
    modelo.fit(X_treino, y_treino)                       # aprende com o treino
    previsoes[nome] = modelo.predict(X_teste)            # prevê o teste (que ele nunca viu)
    teste_m = metricas(y_teste, previsoes[nome])
    treino_m = metricas(y_treino, modelo.predict(X_treino))
    resultados[nome] = {"MAE teste": teste_m["MAE"], "RMSE teste": teste_m["RMSE"],
                        "R² teste": teste_m["R²"], "R² treino": treino_m["R²"]}

# Referência: "modelo" burro que sempre chuta a média do treino
chute = np.full(len(y_teste), y_treino.mean())
resultados["Chute (média)"] = {"MAE teste": mean_absolute_error(y_teste, chute),
                               "RMSE teste": np.sqrt(mean_squared_error(y_teste, chute)),
                               "R² teste": r2_score(y_teste, chute), "R² treino": 0.0}

tabela = pd.DataFrame(resultados).T.round(3)
print("=== REGRESSÃO: prever a compatibilidade (0 a 100) ===\n")
print(tabela.to_string())
melhor = tabela.drop(index="Chute (média)")["MAE teste"].idxmin()
print(f"\nMelhor modelo (menor erro no teste): {melhor} "
      f"-> erra em média {tabela.loc[melhor, 'MAE teste']:.1f} pontos de compatibilidade")

# ----------------------------------------------------------------------
# 4. Gráfico: real x previsto
# ----------------------------------------------------------------------
fig, eixos = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for eixo, (nome, previsto) in zip(eixos, previsoes.items()):
    eixo.scatter(y_teste, previsto, s=8, alpha=0.4, color="#1F5A3E")
    eixo.plot([0, 100], [0, 100], "--", color="#A4161A", label="previsão perfeita")
    eixo.set_title(f"{nome}  (R² = {tabela.loc[nome, 'R² teste']:.2f})")
    eixo.set_xlabel("Compatibilidade REAL")
    eixo.legend(loc="upper left")
eixos[0].set_ylabel("Compatibilidade PREVISTA")
plt.tight_layout(); plt.savefig(IMAGENS / "regressao_real_x_previsto.png", dpi=120); plt.close()
print("\nGráfico salvo em imagens/regressao_real_x_previsto.png")