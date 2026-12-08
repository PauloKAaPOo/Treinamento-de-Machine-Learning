"""
Passo 10 - Features do modelo de match: transformam um PAR (padrinho, criança)
em números que medem a relação entre os dois.

Antes de comparar, os dados do padrinho precisam ser "traduzidos":
  - os hobbies dele usam palavras diferentes dos interesses das crianças
    ("futebol", "games"...), então viram as mesmas categorias ("esporte", "eletronico"...);
  - o texto dos filhos ("8-M-esporte; 5-F-arte") vira listas de idades e de interesses.
"""
import unicodedata

import numpy as np
import pandas as pd


def normalizar(texto):
    """'  Vôlei ' -> 'volei': minúsculas, sem acento e sem espaços nas pontas."""
    sem_acento = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return sem_acento.lower().strip()


# Tradução: hobby do padrinho -> categoria de interesse das crianças.
# As chaves ficam SEM acento e em minúsculas, porque o texto digitado passa por normalizar().
# Os sinônimos (volei, videogame, desenhar...) não mudam o treino: lá só existem os 9 hobbies oficiais.
HOBBY_PARA_INTERESSE = {
    # hobbies oficiais do cadastro
    "futebol": "esporte", "corrida": "esporte", "leitura": "leitura", "musica": "musica",
    "games": "eletronico", "artesanato": "arte", "viajar": "ar_livre",
    "cinema": None, "cozinhar": None,          # sem categoria equivalente: não contam
    # as 7 categorias que o padrinho marca no site apontam para elas mesmas
    # ("eletrônico", "música" e "Esporte" também funcionam: o normalizar() tira acento e maiúscula)
    "brinquedo": "brinquedo", "esporte": "esporte", "arte": "arte",
    "eletronico": "eletronico", "ar_livre": "ar_livre", "ar livre": "ar_livre",
    # ("leitura" e "musica" já estão nos hobbies oficiais, acima)
    # sinônimos comuns
    "volei": "esporte", "basquete": "esporte", "natacao": "esporte", "academia": "esporte",
    "ciclismo": "esporte", "bicicleta": "esporte", "skate": "esporte", "luta": "esporte",
    "videogame": "eletronico", "jogos": "eletronico", "tecnologia": "eletronico", "computador": "eletronico",
    "ler": "leitura", "livros": "leitura", "escrever": "leitura",
    "desenhar": "arte", "desenho": "arte", "pintar": "arte", "pintura": "arte", "fotografia": "arte",
    "cantar": "musica", "tocar violao": "musica", "violao": "musica", "danca": "musica", "dancar": "musica",
    "trilha": "ar_livre", "praia": "ar_livre", "acampar": "ar_livre", "pescar": "ar_livre",
    "brinquedos": "brinquedo", "lego": "brinquedo", "colecionar": "brinquedo",
}


def hobbies_desconhecidos(texto):
    """Devolve os hobbies digitados que o sistema não sabe traduzir (para avisar o padrinho)."""
    if pd.isna(texto):
        return []
    return [h.strip() for h in str(texto).split(",")
            if h.strip() and normalizar(h) not in HOBBY_PARA_INTERESSE]

FEATURES_MATCH = [
    "afinidade_padrinho",        # gostos do padrinho x gostos da criança (0 a 1)
    "afinidade_filhos",          # gostos dos filhos x gostos da criança (0 a 1)
    "menor_diferenca_idade",     # menor diferença entre a criança e algum filho (99 = sem informação)
    "tem_filho_idade_proxima",   # 1 se essa diferença é de até 2 anos
    "informou_filhos",           # 1 se o padrinho detalhou os filhos
    "mesmo_bairro",              # 1 se o padrinho mora no bairro da instituição
    "cabe_no_orcamento",         # 1 se o presente cabe no valor que o padrinho quer gastar
]


def hobbies_para_interesses(texto):
    """'futebol, cinema, leitura' -> {'esporte', 'leitura'}"""
    if pd.isna(texto):
        return set()
    traduzidos = {HOBBY_PARA_INTERESSE.get(normalizar(h)) for h in str(texto).split(",")}
    return {t for t in traduzidos if t}


def ler_filhos(texto):
    """'8-M-esporte; 5-F-arte' -> ([8, 5], {'esporte', 'arte'}). Sem detalhes -> ([], set())."""
    if pd.isna(texto):
        return [], set()
    idades, interesses = [], set()
    for filho in str(texto).split(";"):
        partes = filho.strip().split("-")
        if len(partes) == 3:                       # ignora pedaços mal escritos
            idades.append(int(partes[0]))
            interesses.add(partes[2])
    return idades, interesses


def _conjunto(texto):
    return set() if pd.isna(texto) else set(str(texto).split("|"))


def _jaccard(a, b):
    """Itens em comum / itens no total (0 a 1). Algum lado vazio -> 0."""
    return len(a & b) / len(a | b) if a and b else 0.0


def calcular_features_match(pares):
    """
    Recebe uma tabela em que cada linha é um par, com as colunas da criança
    (interesses, idade, bairro_instituicao, valor_estimado) e do padrinho
    (hobbies, detalhes_filhos, bairro, orcamento). Devolve a tabela com as features.
    """
    df = pares.copy()
    gostos_crianca = df["interesses"].map(_conjunto)
    gostos_padrinho = df["hobbies"].map(hobbies_para_interesses)
    filhos = df["detalhes_filhos"].map(ler_filhos)

    df["afinidade_padrinho"] = [_jaccard(c, p) for c, p in zip(gostos_crianca, gostos_padrinho)]
    df["afinidade_filhos"] = [_jaccard(c, f[1]) for c, f in zip(gostos_crianca, filhos)]
    df["menor_diferenca_idade"] = [
        min(abs(i - idade) for i in f[0]) if f[0] and not pd.isna(idade) else 99
        for f, idade in zip(filhos, df["idade"])
    ]
    df["tem_filho_idade_proxima"] = (df["menor_diferenca_idade"] <= 2).astype(int)
    df["informou_filhos"] = df["detalhes_filhos"].notna().astype(int)
    mesmo = [not pd.isna(b) and not pd.isna(bi) and normalizar(b) == normalizar(bi)
             for b, bi in zip(df["bairro"], df["bairro_instituicao"])]
    df["mesmo_bairro"] = np.array(mesmo, dtype=int)                                # 'turu' = 'Turu'; vazio nunca é igual
    df["uso_orcamento"] = df["valor_estimado"] / df["orcamento"]                   # vazio continua vazio
    # Sim/não (degrau), e não uma reta: dentro do orçamento, o preço não deve tirar pontos.
    df["cabe_no_orcamento"] = np.where(df["uso_orcamento"].isna(), np.nan, (df["uso_orcamento"] <= 1).astype(float))
    return df
