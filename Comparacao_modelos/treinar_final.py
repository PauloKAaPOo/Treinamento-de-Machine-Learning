"""
PASSO 5 - Treinar e SALVAR o modelo escolhido (Regressão Logística).

Nos Passos 2 a 4 treinamos com 80% dos dados e guardamos 20% para a prova (teste).
Agora que o modelo já foi aprovado, treinamos com 100% dos dados: quanto mais exemplos,
melhor ele aprende. O resultado é salvo em modelo/modelo_final.joblib, para ser usado sem retreinar.

Rode com:  python treinar_final.py
Gera:      modelo/modelo_final.joblib e imagens/modelo_final_pesos.png
"""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from preparar_dados import ARQUIVO, FEATURES, IMAGENS, MODELO_FINAL, TARGET_CLASSIFICACAO

# ----------------------------------------------------------------------
# 1. Todos os dados
# ----------------------------------------------------------------------
dados = pd.read_csv(ARQUIVO)
X, y = dados[FEATURES], dados[TARGET_CLASSIFICACAO]
print(f"Treinando com {len(dados)} pares ({y.mean():.1%} aceitos)")

# ----------------------------------------------------------------------
# 2. O modelo que venceu no Passo 4, com UMA diferença: sem class_weight="balanced".
#    O "balanced" ajudava a ACHAR mais padrinhos que aceitam (recall), mas infla as
#    probabilidades: um padrinho com 40% de chance real aparecia com ~65%.
#    Aqui vamos MOSTRAR a chance para o usuário, então ela precisa ser realista.
#    A ORDEM dos candidatos (quem é o melhor) praticamente não muda.
# ----------------------------------------------------------------------
modelo = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
modelo.fit(X, y)

# ----------------------------------------------------------------------
# 3. Salvar: o modelo + a lista de features na ordem certa
#    (quem usar o modelo depois precisa mandar as colunas na MESMA ordem)
# ----------------------------------------------------------------------
joblib.dump({"modelo": modelo, "features": FEATURES}, MODELO_FINAL)
print("Modelo salvo em modelo/modelo_final.joblib")

# ----------------------------------------------------------------------
# 4. O que o modelo aprendeu: o PESO de cada feature
#    Vantagem da Logística: dá para ler o "raciocínio" dela.
#    Peso positivo = aumenta a chance de aceitar; negativo = diminui.
#    Como as colunas foram padronizadas, os pesos podem ser comparados entre si.
# ----------------------------------------------------------------------
pesos = pd.Series(modelo[-1].coef_[0], index=FEATURES).sort_values()
print("\nPeso de cada feature (do que mais atrapalha ao que mais ajuda):")
print(pesos.round(2).to_string())

plt.figure(figsize=(8, 6))
plt.barh(pesos.index, pesos.values, color=["#A4161A" if p < 0 else "#1F5A3E" for p in pesos])
plt.axvline(0, color="gray", linewidth=0.8)
plt.title("O que a Regressão Logística aprendeu\n(verde ajuda a aceitar, vermelho atrapalha)")
plt.xlabel("Peso (com as colunas padronizadas)")
plt.tight_layout(); plt.savefig(IMAGENS / "modelo_final_pesos.png", dpi=120); plt.close()
print("\nGráfico salvo em imagens/modelo_final_pesos.png")