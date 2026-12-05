"""
PASSO 4 - PADRINHO IDEAL: usar os 6 modelos para escolher o melhor padrinho de cada pedido.

Como funciona, para cada pedido do TESTE (100 pedidos, 10 candidatos cada):
  1. o modelo dá uma NOTA a cada um dos 10 candidatos;
       - modelos de regressão: a compatibilidade prevista;
       - modelos de classificação: a chance (ou a confiança) de o padrinho aceitar;
  2. o candidato com a MAIOR nota é o escolhido;
  3. comparamos com o gabarito (coluna padrinho_ideal).

Rode com:  python padrinho_ideal.py
Gera:      imagens/padrinho_ideal_acertos.png
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from xgboost import XGBClassifier, XGBRegressor

from preparar_dados import (FEATURES, GABARITO_IDEAL, IMAGENS, TARGET_CLASSIFICACAO, TARGET_REGRESSAO,
                            carregar_e_dividir)

# ----------------------------------------------------------------------
# 1. Dados (do Passo 1)
# ----------------------------------------------------------------------
treino, teste = carregar_e_dividir()
X_treino, X_teste = treino[FEATURES], teste[FEATURES]
proporcao = (treino[TARGET_CLASSIFICACAO] == 0).sum() / (treino[TARGET_CLASSIFICACAO] == 1).sum()

# ----------------------------------------------------------------------
# 2. Os 6 modelos (os mesmos dos Passos 2 e 3)
#    (tarefa, target que ele aprende, modelo)
# ----------------------------------------------------------------------
modelos = {
    "Regressão Linear": ("Regressão", TARGET_REGRESSAO,
                         make_pipeline(StandardScaler(), LinearRegression())),
    "SVM (SVR)": ("Regressão", TARGET_REGRESSAO,
                  make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10, epsilon=1))),
    "XGBoost (regressão)": ("Regressão", TARGET_REGRESSAO,
                            XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=42)),
    "Regressão Logística": ("Classificação", TARGET_CLASSIFICACAO,
                            make_pipeline(StandardScaler(),
                                          LogisticRegression(class_weight="balanced", max_iter=1000))),
    "SVM (SVC)": ("Classificação", TARGET_CLASSIFICACAO,
                  make_pipeline(StandardScaler(),
                                SVC(kernel="rbf", C=1, class_weight="balanced", random_state=42))),
    "XGBoost (classificação)": ("Classificação", TARGET_CLASSIFICACAO,
                                XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05,
                                              scale_pos_weight=proporcao, random_state=42)),
}


def nota(modelo, X):
    """Quanto maior, melhor o candidato. Regressão: compatibilidade prevista.
    Classificação: probabilidade de aceitar (ou, no SVM, a distância até a fronteira)."""
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, 1]
    if hasattr(modelo, "decision_function"):
        return modelo.decision_function(X)
    return modelo.predict(X)


def avaliar_escolhas(candidatos, coluna_nota):
    """Para cada pedido, ordena os candidatos pela nota e confere com o gabarito."""
    ranking = candidatos.sort_values(["pedido_id", coluna_nota], ascending=[True, False])
    ranking["posicao"] = ranking.groupby("pedido_id").cumcount() + 1       # 1 = maior nota
    ideal = ranking[ranking[GABARITO_IDEAL] == 1]                          # onde ficou o verdadeiro ideal
    escolhido = ranking[ranking["posicao"] == 1]                           # quem o modelo escolheu
    return {
        "acertou o ideal (top 1)": (ideal["posicao"] == 1).mean(),
        "ideal no top 3": (ideal["posicao"] <= 3).mean(),
        "compatibilidade do escolhido": escolhido[TARGET_REGRESSAO].mean(),
        "escolhido cabe no orçamento": escolhido["cabe_no_orcamento"].mean(),
    }


# ----------------------------------------------------------------------
# 3. Treinar cada modelo e escolher o padrinho de cada pedido do teste
# ----------------------------------------------------------------------
candidatos = teste.copy()
resultados = {}
for nome, (tarefa, target, modelo) in modelos.items():
    modelo.fit(X_treino, treino[target])
    candidatos[nome] = nota(modelo, X_teste)
    resultados[nome] = {"tarefa": tarefa, "aprende": target, **avaliar_escolhas(candidatos, nome)}

# Referências
rng = np.random.default_rng(42)
candidatos["acaso"] = rng.random(len(candidatos))                      # escolher sem critério
resultados["Acaso"] = {"tarefa": "-", "aprende": "-", **avaliar_escolhas(candidatos, "acaso")}
resultados["Gabarito (o ideal)"] = {"tarefa": "-", "aprende": "-",
                                    **avaliar_escolhas(candidatos, TARGET_REGRESSAO)}

tabela = pd.DataFrame(resultados).T
for coluna in ["acertou o ideal (top 1)", "ideal no top 3", "escolhido cabe no orçamento"]:
    tabela[coluna] = (tabela[coluna].astype(float) * 100).round(0).astype(int).astype(str) + "%"
tabela["compatibilidade do escolhido"] = tabela["compatibilidade do escolhido"].astype(float).round(1)

print(f"=== PADRINHO IDEAL: {teste['pedido_id'].nunique()} pedidos do teste, "
      f"{teste.groupby('pedido_id').size().iloc[0]} candidatos cada ===\n")
print(tabela.to_string())
modelos_reais = tabela.drop(index=["Acaso", "Gabarito (o ideal)"])
melhor = modelos_reais["compatibilidade do escolhido"].astype(float).idxmax()
print(f"\nMelhor para escolher o padrinho: {melhor}")

# ----------------------------------------------------------------------
# 4. Exemplo: um pedido, os 10 candidatos e a escolha do melhor modelo
# ----------------------------------------------------------------------
# primeiro pedido em que o melhor modelo acertou (troque por qualquer pedido_id do teste)
escolhidos = candidatos.loc[candidatos.groupby("pedido_id")[melhor].idxmax()]
pedido = escolhidos.loc[escolhidos[GABARITO_IDEAL] == 1, "pedido_id"].iloc[0]
exemplo = (candidatos[candidatos["pedido_id"] == pedido]
           .sort_values(melhor, ascending=False)
           [["padrinho_id", "interesses_padrinho", "bairro_padrinho", "orcamento", melhor,
             TARGET_REGRESSAO, GABARITO_IDEAL]])
linha = candidatos[candidatos["pedido_id"] == pedido].iloc[0]
print(f"\nExemplo - pedido {pedido} (a 1ª linha é a escolha do modelo): criança de {linha['idade_crianca']} anos, "
      f"gosta de {linha['interesses_crianca'].replace('|', ', ')}, pediu {linha['presente_pedido']} "
      f"(R$ {linha['valor_pedido']:.2f}), instituição no {linha['bairro_instituicao']}")
print(exemplo.round(3).to_string(index=False))

# ----------------------------------------------------------------------
# 5. Gráfico
# ----------------------------------------------------------------------
grafico = pd.DataFrame({
    "Acertou o ideal (top 1)": [float(v.rstrip("%")) for v in tabela["acertou o ideal (top 1)"]],
    "Ideal no top 3": [float(v.rstrip("%")) for v in tabela["ideal no top 3"]],
}, index=tabela.index).drop(index="Gabarito (o ideal)")
grafico.plot.barh(figsize=(9, 5), color=["#1F5A3E", "#C9A24A"])
plt.xlabel("% dos pedidos")
plt.title("Quem escolhe melhor o padrinho ideal?")
plt.gca().invert_yaxis()
plt.tight_layout(); plt.savefig(IMAGENS / "padrinho_ideal_acertos.png", dpi=120); plt.close()
print("\nGráfico salvo em imagens/padrinho_ideal_acertos.png")