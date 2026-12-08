"""
Passo 4 - Explora os dados com gráficos.

Lê os CSVs, mostra um resumo no terminal e salva os gráficos em graficos/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # deixa as pastas do projeto importáveis

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from constantes import DADOS, GRAFICOS, REGRAS_ESPERA

sns.set_theme(style="whitegrid")
criancas = pd.read_csv(DADOS / "criancas.csv")
padrinhos = pd.read_csv(DADOS / "padrinhos.csv")

# ---------- Resumo no terminal ----------
print("CRIANÇAS:", criancas.shape, "| PADRINHOS:", padrinhos.shape)
print("\nTipos das colunas das crianças:")
print(criancas.dtypes)
print("\nLinhas duplicadas -> crianças:", criancas.duplicated().sum(), "| padrinhos:", padrinhos.duplicated().sum())
print("\nResumo numérico das crianças:")
print(criancas.describe().round(1))


def salvar(nome):
    plt.tight_layout()
    plt.savefig(GRAFICOS / f"{nome}.png", dpi=120)
    plt.close()


# 1. Quanto falta em cada coluna (%)
fig, eixos = plt.subplots(1, 2, figsize=(13, 5))
for eixo, (titulo, df) in zip(eixos, [("Crianças", criancas), ("Padrinhos", padrinhos)]):
    faltando = (df.isna().mean() * 100).sort_values()
    faltando = faltando[faltando > 0]
    eixo.barh(faltando.index, faltando.values, color="#A4161A")
    eixo.set_title(f"{titulo}: % de campos vazios")
    eixo.set_xlabel("% vazio")
salvar("01_campos_vazios")

# 2. O target: quantas receberam e quantas não
contagem = criancas.drop_duplicates()["recebeu_presente"].map({1: "Recebeu", 0: "Não recebeu"}).value_counts()
plt.figure(figsize=(6, 4))
plt.bar(contagem.index, contagem.values, color=["#1F5A3E", "#A4161A"])
plt.title("Crianças que receberam presente (target)")
plt.ylabel("Quantidade")
salvar("02_target")

# 3. Taxa de recebimento por idade
plt.figure(figsize=(8, 4))
taxa_idade = criancas.groupby("idade")["recebeu_presente"].mean() * 100
plt.plot(taxa_idade.index, taxa_idade.values, marker="o", color="#A4161A")
plt.title("% que recebeu presente, por idade")
plt.xlabel("Idade da criança")
plt.ylabel("% que recebeu")
salvar("03_taxa_por_idade")

# 4. Taxa de recebimento por tempo de espera
# As faixas são as mesmas da regra dos dias (constantes.py): até 7, 8-14, 15-21 e mais de 21 dias
limites = sorted(dias for dias, _ in REGRAS_ESPERA)
faixas = pd.cut(criancas["dias_esperando"], bins=[-1, *limites, float("inf")],
                labels=[f"0-{limites[0]}"] + [f"{a + 1}-{b}" for a, b in zip(limites, limites[1:])]
                + [f"mais de {limites[-1]}"])
taxa_espera = criancas.groupby(faixas, observed=True)["recebeu_presente"].mean() * 100
plt.figure(figsize=(8, 4))
plt.bar(taxa_espera.index.astype(str), taxa_espera.values, color="#1F5A3E")
plt.title("% que recebeu presente, por dias de espera")
plt.xlabel("Dias esperando")
plt.ylabel("% que recebeu")
salvar("04_taxa_por_espera")

# 5. Valor do pedido: o boxplot mostra os valores absurdos (outliers)
plt.figure(figsize=(8, 3))
sns.boxplot(x=criancas["valor_estimado"], color="#C9A24A")
plt.title("Valor estimado dos pedidos (os pontos isolados são suspeitos)")
salvar("05_valor_outliers")

# 6. Padrinhos: quantos filhos e quem detalhou os filhos
com_filhos = padrinhos[padrinhos["tem_filhos"] == "Sim"]
detalhou = com_filhos["detalhes_filhos"].notna().map({True: "Detalhou os filhos", False: "Não detalhou"}).value_counts()
fig, eixos = plt.subplots(1, 2, figsize=(11, 4))
padrinhos["qtd_filhos"].value_counts(dropna=False).sort_index().plot.bar(ax=eixos[0], color="#1F5A3E")
eixos[0].set_title("Padrinhos por quantidade de filhos (nan = não informou)")
eixos[1].pie(detalhou.values, labels=detalhou.index, autopct="%1.0f%%", colors=["#A4161A", "#C9A24A"])
eixos[1].set_title("Padrinhos com filhos")
salvar("06_padrinhos_filhos")

print("\nGráficos salvos na pasta graficos/")