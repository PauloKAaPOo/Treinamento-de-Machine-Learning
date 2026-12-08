"""
Validação dos dois modelos com dados NOVOS, COMPLETOS e LIMPOS.

Diferente do gerar_dados.py (que suja os dados de propósito, para treinar a limpeza),
aqui todos os campos vêm preenchidos, sem duplicatas e sem erros de digitação.
Nada precisa ser tratado: os dados já saem prontos para o teste.

O que o script faz:
  1. Cria crianças, padrinhos e pares NOVOS (semente diferente da do treino).
  2. Sorteia a resposta verdadeira de cada um com a MESMA regra escondida do treino
     (recebeu_presente para as crianças, aceitou para os pares).
  3. Confere que os dados estão completos (0 vazios, 0 duplicados).
  4. Mede o modelo de RISCO e o modelo de MATCH contra essas respostas.
  5. Testa o SISTEMA inteiro: as cartinhas sugeridas são mais aceitas que as escolhidas ao acaso?

Rode com:  python verificacoes/validar_modelo.py
Resultado: métricas no terminal, gráficos em graficos/validacao_*.png e dados em dados/validacao_*.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # deixa as pastas do projeto importáveis

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_score, recall_score, roc_auc_score, roc_curve)

from constantes import BAIRROS, DADOS, ESPERA_MAXIMA, GRAFICOS, HOBBIES, IDADE_MAX, IDADE_MIN, INTERESSES, NOMES, PRESENTES
from features_match import FEATURES_MATCH, calcular_features_match
from preparar import preparar
from recomendar import modelo_match, modelo_risco, recomendar

SEMENTE = 2028                  # diferente das sementes do treino (42 e 7): dados nunca vistos
N_CRIANCAS = 400
N_PADRINHOS = 100
SUGESTOES_POR_PADRINHO = 20     # igual ao histórico de treino (gerar_pares.py)

rng = np.random.default_rng(SEMENTE)


# ======================================================================
# 1. CRIAÇÃO DOS DADOS (todos os campos preenchidos)
# ======================================================================
def criar_crianca(i):
    interesses = list(rng.choice(INTERESSES, size=int(rng.integers(1, 4)), replace=False))
    categoria = interesses[0]                                   # o pedido combina com o 1º gosto
    presente, preco = PRESENTES[categoria][int(rng.integers(len(PRESENTES[categoria])))]
    return {
        "crianca_id": 5000 + i,
        "primeiro_nome": str(rng.choice(NOMES)),
        "idade": int(rng.integers(IDADE_MIN, IDADE_MAX + 1)),
        "genero": str(rng.choice(["M", "F"])),
        "bairro_instituicao": str(rng.choice(BAIRROS)),
        "escreveu_carta": "Sim",
        "texto_carta": f"Querido Papai Noel, eu queria {presente.lower()}.",
        "presente_pedido": presente,
        "categoria_pedido": categoria,
        "valor_estimado": round(preco * rng.uniform(0.9, 1.2), 2),
        "interesses": "|".join(interesses),
        "dias_esperando": int(rng.integers(0, ESPERA_MAXIMA + 1)),
    }


def criar_padrinho(i):
    qtd_filhos = int(rng.choice([0, 1, 2, 3], p=[0.4, 0.3, 0.2, 0.1]))
    filhos = "; ".join(f"{rng.integers(1, 18)}-{rng.choice(['M', 'F'])}-{rng.choice(INTERESSES)}"
                       for _ in range(qtd_filhos))
    return {
        "padrinho_id": 9000 + i,
        "bairro": str(rng.choice(BAIRROS)),
        "hobbies": ", ".join(rng.choice(HOBBIES, size=int(rng.integers(1, 4)), replace=False)),
        "tem_filhos": "Sim" if qtd_filhos else "Não",
        "qtd_filhos": qtd_filhos,
        # quem não tem filhos fica com o texto "nenhum" (um valor, não um vazio)
        "detalhes_filhos": filhos if qtd_filhos else "nenhum",
        "orcamento": float(rng.choice([50, 100, 150, 200, 300])),
    }


# ======================================================================
# 2. RESPOSTAS VERDADEIRAS (mesma regra escondida usada para criar o treino)
# ======================================================================
def chance_de_receber(c):
    """Mesma fórmula do gerar_dados.py (Passo 3)."""
    z = (-0.9
         - 0.12 * (c["idade"] - 8)
         + 0.9                                   # todas têm pedido
         - 0.006 * (c["valor_estimado"] - 100)
         + 0.5                                   # todas informaram os gostos
         + 0.4                                   # todas escreveram a carta
         + rng.normal(0, 0.7))
    return 1 / (1 + np.exp(-z))


def chance_de_aceitar(feats):
    """Mesma fórmula do gerar_pares.py (Passo 10)."""
    z = (-2.0
         + 2.4 * feats["afinidade_padrinho"]
         + 1.5 * feats["afinidade_filhos"]
         + 1.1 * feats["tem_filho_idade_proxima"]
         + 0.8 * feats["mesmo_bairro"]
         - 2.5 * (feats["uso_orcamento"] > 1).astype(int)
         + rng.normal(0, 0.8, len(feats)))
    return 1 / (1 + np.exp(-z))


def para_o_modelo(padrinhos):
    """O código dos modelos entende filho vazio (NaN) como 'sem detalhes'; 'nenhum' vira isso."""
    p = padrinhos.copy()
    p["detalhes_filhos"] = p["detalhes_filhos"].replace("nenhum", np.nan)
    return p


criancas = pd.DataFrame([criar_crianca(i) for i in range(1, N_CRIANCAS + 1)])
criancas["recebeu_presente"] = [int(rng.random() < chance_de_receber(c)) for _, c in criancas.iterrows()]

padrinhos = pd.DataFrame([criar_padrinho(i) for i in range(1, N_PADRINHOS + 1)])

lotes = []
for _, p in para_o_modelo(padrinhos).iterrows():
    sugeridas = criancas.sample(SUGESTOES_POR_PADRINHO, random_state=int(rng.integers(1_000_000)))
    lotes.append(sugeridas.assign(padrinho_id=p["padrinho_id"], bairro=p["bairro"], hobbies=p["hobbies"],
                                  detalhes_filhos=p["detalhes_filhos"], orcamento=p["orcamento"]))
pares = calcular_features_match(pd.concat(lotes, ignore_index=True))
pares["aceitou"] = (rng.random(len(pares)) < chance_de_aceitar(pares)).astype(int)

criancas.to_csv(DADOS / "validacao_criancas.csv", index=False)
padrinhos.to_csv(DADOS / "validacao_padrinhos.csv", index=False)
pares.to_csv(DADOS / "validacao_pares.csv", index=False)

# ======================================================================
# 3. CONFERÊNCIA: os dados estão mesmo completos?
# ======================================================================
print("=" * 70)
print(f"1. DADOS NOVOS CRIADOS (semente {SEMENTE})")
print("=" * 70)
for nome, df in [("crianças", criancas), ("padrinhos", padrinhos)]:
    print(f"{nome:10}: {len(df):4} linhas | campos vazios: {df.isna().sum().sum()} | "
          f"linhas duplicadas: {df.duplicated().sum()}")
print(f"pares     : {len(pares):4} linhas ({N_PADRINHOS} padrinhos x {SUGESTOES_POR_PADRINHO} sugestões)")
print(f"crianças que receberam presente: {criancas['recebeu_presente'].mean():.1%}")
print(f"pares aceitos: {pares['aceitou'].mean():.1%}")


# ======================================================================
# 4. MÉTRICAS DOS DOIS MODELOS
# ======================================================================
def medir(nome, y_real, prob, rotulos):
    previsto = (prob >= 0.5).astype(int)
    chute = np.full(len(y_real), int(y_real.mean() >= 0.5))          # sempre chuta a classe maior
    print(f"\n--- {nome} ---")
    print(f"Acurácia:                 {accuracy_score(y_real, previsto):.3f}  "
          f"(chutar sempre '{rotulos[chute[0]]}' daria {accuracy_score(y_real, chute):.3f})")
    print(f"Acurácia balanceada:      {balanced_accuracy_score(y_real, previsto):.3f}  (chute = 0.500)")
    print(f"ROC-AUC:                  {roc_auc_score(y_real, prob):.3f}  (chute = 0.500)")
    print(f"Recall '{rotulos[0]}': {recall_score(y_real, previsto, pos_label=0):.3f}")
    print(f"Recall '{rotulos[1]}': {recall_score(y_real, previsto, pos_label=1):.3f}")
    print(f"Precisão '{rotulos[1]}': {precision_score(y_real, previsto, zero_division=0):.3f}")
    matriz = pd.DataFrame(confusion_matrix(y_real, previsto),
                          index=[f"real: {r}" for r in rotulos], columns=[f"previu: {r}" for r in rotulos])
    print(matriz.to_string())
    return roc_curve(y_real, prob)


print("\n" + "=" * 70)
print("2. MODELOS CONTRA AS RESPOSTAS VERDADEIRAS")
print("=" * 70)
prob_receber = modelo_risco.predict_proba(preparar(criancas.drop(columns="recebeu_presente")))[:, 1]
roc_risco = medir("Modelo de RISCO (a criança vai receber presente?)",
                  criancas["recebeu_presente"].to_numpy(), prob_receber, ("Não recebeu", "Recebeu"))

prob_aceitar = modelo_match.predict_proba(pares[FEATURES_MATCH])[:, 1]
roc_match = medir("Modelo de MATCH (o padrinho vai aceitar a cartinha?)",
                  pares["aceitou"].to_numpy(), prob_aceitar, ("Recusou", "Aceitou"))

plt.figure(figsize=(6, 5))
for (fpr, tpr, _), nome, cor in [(roc_risco, "Risco", "#A4161A"), (roc_match, "Match", "#1F5A3E")]:
    plt.plot(fpr, tpr, color=cor, label=nome)
plt.plot([0, 1], [0, 1], "--", color="gray", label="Chute")
plt.xlabel("Falsos positivos"); plt.ylabel("Verdadeiros positivos")
plt.title("Curva ROC nos dados de validação")
plt.legend(); plt.tight_layout(); plt.savefig(GRAFICOS / "validacao_roc.png", dpi=120); plt.close()

# ======================================================================
# 5. O SISTEMA INTEIRO: sugestões x escolha ao acaso
# ======================================================================
print("\n" + "=" * 70)
print("3. SISTEMA COMPLETO: as sugestões são mais aceitas que o acaso?")
print("=" * 70)
cartinhas = criancas.drop(columns="recebeu_presente")
resultados = []
for _, p in para_o_modelo(padrinhos).iterrows():
    sugestoes, _ = recomendar(p.to_dict(), p["orcamento"], cartinhas)
    if sugestoes.empty:
        continue
    cabem = cartinhas[cartinhas["valor_estimado"] <= p["orcamento"]]
    acaso = cabem.sample(len(sugestoes), random_state=int(rng.integers(1_000_000)))
    for grupo, linhas in [("Sistema", sugestoes), ("Acaso", acaso)]:
        base = linhas[cartinhas.columns].assign(bairro=p["bairro"], hobbies=p["hobbies"],
                                               detalhes_filhos=p["detalhes_filhos"], orcamento=p["orcamento"])
        chance = chance_de_aceitar(calcular_features_match(base))   # chance VERDADEIRA de aceite
        resultados.append({"grupo": grupo, "aceitas": (rng.random(len(chance)) < chance).sum(),
                           "sugeridas": len(chance)})

res = pd.DataFrame(resultados).groupby("grupo").sum(numeric_only=True)
res["taxa_aceite"] = res["aceitas"] / res["sugeridas"]
for grupo in ["Sistema", "Acaso"]:
    print(f"{grupo:8}: {int(res.loc[grupo, 'aceitas'])} de {int(res.loc[grupo, 'sugeridas'])} "
          f"cartinhas aceitas = {res.loc[grupo, 'taxa_aceite']:.1%}")
ganho = res.loc["Sistema", "taxa_aceite"] / res.loc["Acaso", "taxa_aceite"]
print(f"\nO sistema conseguiu {ganho:.1f}x mais aceites que escolher ao acaso.")

plt.figure(figsize=(5, 4))
plt.bar(["Acaso", "Sistema"], res.loc[["Acaso", "Sistema"], "taxa_aceite"] * 100, color=["#888888", "#1F5A3E"])
plt.ylabel("% de cartinhas aceitas"); plt.title("Sistema x escolha ao acaso")
plt.tight_layout(); plt.savefig(GRAFICOS / "validacao_sistema.png", dpi=120); plt.close()
print("\nGráficos salvos: graficos/validacao_roc.png e graficos/validacao_sistema.png")