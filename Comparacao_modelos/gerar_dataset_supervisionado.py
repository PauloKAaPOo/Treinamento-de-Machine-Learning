"""
Gera um dataset CSV para APRENDIZADO SUPERVISIONADO: padrinho ideal para cada pedido de criança.

Cada LINHA é um PAR (pedido de uma criança x um padrinho candidato), com:
  - os dados da criança e do pedido;
  - os dados do padrinho;
  - features calculadas do par (o quanto os dois combinam);
  - três RESPOSTAS (targets), para escolher o tipo de tarefa:
      compatibilidade  -> número de 0 a 100           (REGRESSÃO / predição)
      aceitou          -> 1 = aceitou, 0 = recusou     (CLASSIFICAÇÃO binária)
      padrinho_ideal   -> 1 = o melhor candidato daquele pedido, 0 = os outros
                          (CLASSIFICAÇÃO / ranking: "qual padrinho escolher?")

As respostas vêm de uma REGRA ESCONDIDA (fórmula + ruído). O modelo não vê a fórmula:
precisa descobrir o padrão a partir das colunas, como faria com dados reais.

Rode com:
    python gerar_dataset_supervisionado.py                  (usa N_LINHAS abaixo)
    python gerar_dataset_supervisionado.py --linhas 20000   (muda só nesta execução)
"""
import argparse
import math

import numpy as np
import pandas as pd

# ======================================================================
# PARÂMETROS
# ======================================================================
N_LINHAS = 5000                # quantidade de linhas do CSV (pares pedido x padrinho)
CANDIDATOS_POR_PEDIDO = 10     # quantos padrinhos são avaliados para cada pedido
TAXA_VAZIOS = 0.0              # 0.0 = dados completos; ex.: 0.05 = 5% de vazios em algumas colunas
SEMENTE = 42                   # mesma semente = mesmo CSV
ARQUIVO = "dataset_padrinho_ideal.csv"

# ======================================================================
# LISTAS OFICIAIS
# ======================================================================
INTERESSES = ["brinquedo", "esporte", "leitura", "arte", "eletronico", "ar_livre", "musica"]
BAIRROS = ["Centro", "Renascença", "Cohama", "Turu", "Angelim", "Cohab", "Calhau", "São Francisco"]
PROFISSOES = ["professor", "engenheiro", "médico", "comerciante", "advogado", "estudante",
              "enfermeiro", "programador", "autônomo", "aposentado"]
FAIXAS_PREFERIDAS = ["3-6", "7-10", "11-14", "15-17", "qualquer"]
PRESENTES = {  # categoria -> (presente, preço médio em R$)
    "brinquedo": [("Carrinho de controle", 120), ("Boneca", 80), ("Lego", 150), ("Quebra-cabeça", 45)],
    "esporte": [("Bola de futebol", 70), ("Patins", 180), ("Bicicleta", 450), ("Chuteira", 130)],
    "leitura": [("Kit de livros", 90), ("Gibis", 40), ("Livro de histórias", 50)],
    "arte": [("Kit de pintura", 60), ("Massinha de modelar", 30), ("Lápis de cor", 35)],
    "eletronico": [("Fone de ouvido", 90), ("Videogame portátil", 300), ("Relógio digital", 70)],
    "ar_livre": [("Pipa", 25), ("Barraca infantil", 160), ("Kit de praia", 55)],
    "musica": [("Teclado infantil", 140), ("Violão infantil", 200), ("Microfone", 50)],
}


# ======================================================================
# 1. CRIANÇAS E PEDIDOS
# ======================================================================
def criar_pedidos(quantidade, rng):
    linhas = []
    for i in range(1, quantidade + 1):
        interesses = list(rng.choice(INTERESSES, size=int(rng.integers(1, 4)), replace=False))
        categoria = interesses[0]                                    # o pedido combina com o 1º gosto
        presente, preco = PRESENTES[categoria][int(rng.integers(len(PRESENTES[categoria])))]
        linhas.append({
            "pedido_id": i,
            "crianca_id": 1000 + i,
            "idade_crianca": int(rng.integers(3, 18)),          # 3 a 17 anos
            "genero_crianca": str(rng.choice(["M", "F"])),
            "bairro_instituicao": str(rng.choice(BAIRROS)),
            "interesses_crianca": "|".join(interesses),
            "presente_pedido": presente,
            "categoria_pedido": categoria,
            "valor_pedido": round(preco * rng.uniform(0.9, 1.2), 2),
            "dias_esperando": int(rng.integers(0, 121)),
            "escreveu_carta": int(rng.random() < 0.85),
        })
    return pd.DataFrame(linhas)


# ======================================================================
# 2. PADRINHOS
# ======================================================================
def criar_padrinhos(quantidade, rng):
    linhas = []
    for i in range(1, quantidade + 1):
        qtd_filhos = int(rng.choice([0, 1, 2, 3], p=[0.4, 0.3, 0.2, 0.1]))
        linhas.append({
            "padrinho_id": 5000 + i,
            "idade_padrinho": int(rng.integers(20, 71)),
            "profissao": str(rng.choice(PROFISSOES)),
            "bairro_padrinho": str(rng.choice(BAIRROS)),
            "interesses_padrinho": "|".join(rng.choice(INTERESSES, size=int(rng.integers(1, 4)), replace=False)),
            "qtd_filhos": qtd_filhos,
            "idades_filhos": "|".join(str(rng.integers(1, 18)) for _ in range(qtd_filhos)) or "nenhum",
            "interesses_filhos": "|".join(str(rng.choice(INTERESSES)) for _ in range(qtd_filhos)) or "nenhum",
            "faixa_etaria_preferida": str(rng.choice(FAIXAS_PREFERIDAS, p=[0.2, 0.2, 0.15, 0.1, 0.35])),
            "orcamento": float(rng.choice([50, 100, 150, 200, 300, 500])),
            "apadrinhamentos_anteriores": int(rng.poisson(1.5)),
        })
    return pd.DataFrame(linhas)


# ======================================================================
# 3. FEATURES DO PAR (o quanto criança e padrinho combinam)
# ======================================================================
def jaccard(a, b):
    """Itens em comum / itens no total: 0 = nada em comum, 1 = iguais."""
    return len(a & b) / len(a | b) if a and b else 0.0


def na_faixa(idade, faixa):
    if faixa == "qualquer":
        return 1
    inicio, fim = map(int, faixa.split("-"))
    return int(inicio <= idade <= fim)


def calcular_features(pares):
    df = pares.copy()
    gostos_crianca = df["interesses_crianca"].str.split("|").map(set)
    gostos_padrinho = df["interesses_padrinho"].str.split("|").map(set)
    gostos_filhos = df["interesses_filhos"].map(lambda t: set() if t == "nenhum" else set(t.split("|")))
    idades_filhos = df["idades_filhos"].map(lambda t: [] if t == "nenhum" else [int(i) for i in t.split("|")])

    df["afinidade_gostos"] = [round(jaccard(c, p), 3) for c, p in zip(gostos_crianca, gostos_padrinho)]
    df["pedido_no_gosto_padrinho"] = [int(cat in p) for cat, p in zip(df["categoria_pedido"], gostos_padrinho)]
    df["afinidade_filhos"] = [round(jaccard(c, f), 3) for c, f in zip(gostos_crianca, gostos_filhos)]
    df["menor_diferenca_idade_filho"] = [min(abs(filho - idade) for filho in f) if f else 99
                                         for f, idade in zip(idades_filhos, df["idade_crianca"])]
    df["filho_idade_proxima"] = (df["menor_diferenca_idade_filho"] <= 2).astype(int)
    df["mesmo_bairro"] = (df["bairro_instituicao"] == df["bairro_padrinho"]).astype(int)
    df["idade_na_faixa_preferida"] = [na_faixa(i, f) for i, f in zip(df["idade_crianca"], df["faixa_etaria_preferida"])]
    df["uso_orcamento"] = (df["valor_pedido"] / df["orcamento"]).round(3)
    df["cabe_no_orcamento"] = (df["uso_orcamento"] <= 1).astype(int)
    return df


# ======================================================================
# 4. RESPOSTAS (REGRA ESCONDIDA)
# ======================================================================
def calcular_respostas(df, rng):
    z = (-2.2
         + 2.0 * df["afinidade_gostos"]
         + 1.0 * df["pedido_no_gosto_padrinho"]
         + 1.2 * df["afinidade_filhos"]
         + 1.0 * df["filho_idade_proxima"]
         + 0.7 * df["mesmo_bairro"]
         + 0.6 * df["idade_na_faixa_preferida"]
         + 0.15 * df["apadrinhamentos_anteriores"].clip(upper=5)
         - 3.0 * (1 - df["cabe_no_orcamento"])                  # não cabe no valor: quase nunca dá certo
         + rng.normal(0, 0.6, len(df)))                         # ruído: pessoas são imprevisíveis
    probabilidade = 1 / (1 + np.exp(-z))

    df["compatibilidade"] = (probabilidade * 100).round(1)                          # regressão
    df["aceitou"] = (rng.random(len(df)) < probabilidade).astype(int)               # classificação
    melhor = df.groupby("pedido_id")["compatibilidade"].transform("max")
    df["padrinho_ideal"] = (df["compatibilidade"] == melhor).astype(int)            # ranking
    # empate: fica só o primeiro candidato marcado como ideal
    df.loc[df["padrinho_ideal"].eq(1) & df.duplicated(["pedido_id", "padrinho_ideal"]), "padrinho_ideal"] = 0
    return df


# ======================================================================
# 5. VAZIOS OPCIONAIS (para praticar tratamento de dados)
# ======================================================================
def inserir_vazios(df, taxa, rng):
    if taxa <= 0:
        return df
    for coluna in ["idade_crianca", "valor_pedido", "interesses_padrinho", "idade_padrinho",
                   "profissao", "dias_esperando"]:
        df.loc[rng.random(len(df)) < taxa, coluna] = np.nan
    return df


# ======================================================================
# 6. MONTAGEM DO CSV
# ======================================================================
def gerar(n_linhas=N_LINHAS, candidatos=CANDIDATOS_POR_PEDIDO, semente=SEMENTE, taxa_vazios=TAXA_VAZIOS):
    rng = np.random.default_rng(semente)
    n_pedidos = math.ceil(n_linhas / candidatos)
    n_padrinhos = max(candidatos * 2, n_pedidos // 2)            # padrinhos se repetem entre pedidos

    pedidos = criar_pedidos(n_pedidos, rng)
    padrinhos = criar_padrinhos(n_padrinhos, rng)

    # cada pedido recebe 'candidatos' padrinhos diferentes, sorteados
    escolhidos = [rng.choice(padrinhos.index, size=candidatos, replace=False) for _ in range(n_pedidos)]
    pares = pd.DataFrame({"pedido_id": np.repeat(pedidos["pedido_id"].values, candidatos),
                          "linha_padrinho": np.concatenate(escolhidos)})
    pares = (pares.merge(pedidos, on="pedido_id")
                  .merge(padrinhos, left_on="linha_padrinho", right_index=True)
                  .drop(columns="linha_padrinho"))

    # corta no número exato de linhas ANTES das respostas, para o último pedido também ter o seu "ideal"
    pares = pares.sort_values(["pedido_id", "padrinho_id"]).head(n_linhas).reset_index(drop=True)
    pares = calcular_respostas(calcular_features(pares), rng)
    pares.insert(0, "par_id", range(1, len(pares) + 1))
    return inserir_vazios(pares, taxa_vazios, rng)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Gera o dataset de padrinho ideal.")
    parser.add_argument("--linhas", type=int, default=N_LINHAS, help="quantidade de linhas do CSV")
    parser.add_argument("--candidatos", type=int, default=CANDIDATOS_POR_PEDIDO, help="padrinhos por pedido")
    parser.add_argument("--vazios", type=float, default=TAXA_VAZIOS, help="taxa de vazios (0 a 1)")
    parser.add_argument("--semente", type=int, default=SEMENTE)
    parser.add_argument("--arquivo", default=ARQUIVO)
    args = parser.parse_args()

    dataset = gerar(args.linhas, args.candidatos, args.semente, args.vazios)
    dataset.to_csv(args.arquivo, index=False, encoding="utf-8-sig")   # utf-8-sig: acentos certos no Excel

    print(f"Arquivo: {args.arquivo}")
    print(f"Linhas: {len(dataset)} | colunas: {dataset.shape[1]} | "
          f"pedidos: {dataset['pedido_id'].nunique()} | padrinhos: {dataset['padrinho_id'].nunique()}")
    print(f"Campos vazios: {dataset.isna().sum().sum()}")
    print(f"aceitou = 1: {dataset['aceitou'].mean():.1%} | "
          f"padrinho_ideal = 1: {dataset['padrinho_ideal'].sum()} linhas (1 por pedido) | "
          f"compatibilidade média: {dataset['compatibilidade'].mean():.1f}")