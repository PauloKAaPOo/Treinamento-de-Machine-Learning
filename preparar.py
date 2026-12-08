"""
Passo 5 - Tratamentos dos dados das crianças.

Duas partes:
  1. preparar(df): limpeza linha a linha e criação de colunas novas.
     Não "aprende" nada com os dados, então pode rodar antes da divisão treino/teste.
  2. montar_preprocessador(): os tratamentos que APRENDEM com os dados
     (mediana para preencher vazios, categorias do one-hot). Eles ficam dentro do
     Pipeline e só aprendem com o TREINO, para o teste continuar sendo "novo".
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from constantes import DADOS, INTERESSES

TARGET = "recebeu_presente"

# Colunas que NÃO podem entrar no modelo, e o motivo
COLUNAS_PROIBIDAS = [
    "padrinho_id",       # VAZAMENTO: só existe depois que a criança recebeu (entrega a resposta)
    "crianca_id",        # identificador: não descreve a criança
    "primeiro_nome",     # nome não deve influenciar a chance (e é dado pessoal)
    "texto_carta",       # texto livre: viramos colunas numéricas a partir dele
    "presente_pedido",   # muitos valores diferentes: usamos a categoria do pedido
    "interesses",        # lista em texto: viramos uma coluna 0/1 por interesse
]

# Colunas que o modelo de RISCO usa. Ficam de fora, de propósito:
#   - genero: o gênero não deve mudar a prioridade de uma criança;
#   - dias_esperando: a espera é tratada pela REGRA DOS DIAS do sistema (recomendar.py), não pelo modelo.
NUMERICAS = ["idade", "valor_estimado", "qtd_interesses", "tamanho_carta"]
CATEGORICAS = ["bairro_instituicao", "categoria_pedido"]
BINARIAS = ["escreveu_carta", "tem_pedido", "informou_interesses"] + [f"gosta_{i}" for i in INTERESSES]
VALOR_MAXIMO = 1000      # acima disso consideramos erro de digitação


def preparar(df):
    df = df.copy()

    # 1. Textos "Sim"/"Não" viram 1/0
    df["escreveu_carta"] = (df["escreveu_carta"] == "Sim").astype(int)

    # 2. Colunas que dizem SE a informação existe (a falta também é informação)
    df["tem_pedido"] = df["presente_pedido"].notna().astype(int)
    df["informou_interesses"] = df["interesses"].notna().astype(int)
    df["tamanho_carta"] = df["texto_carta"].fillna("").str.len()

    # 3. A lista de interesses vira uma coluna 0/1 para cada interesse (multi-hot)
    lista = df["interesses"].fillna("").str.split("|")
    for interesse in INTERESSES:
        df[f"gosta_{interesse}"] = lista.apply(lambda itens: int(interesse in itens))
    df["qtd_interesses"] = lista.apply(lambda itens: len([x for x in itens if x]))

    # 4. Valores absurdos (erro de digitação) viram vazio, e depois são preenchidos
    df.loc[df["valor_estimado"] > VALOR_MAXIMO, "valor_estimado"] = np.nan

    # 5. Remove as colunas proibidas (as que existirem neste arquivo)
    return df.drop(columns=[c for c in COLUNAS_PROIBIDAS if c in df.columns])


def montar_preprocessador():
    numericas = SimpleImputer(strategy="median", add_indicator=True)   # vazio -> mediana + coluna "estava vazio"
    categoricas = Pipeline([
        ("preencher", SimpleImputer(strategy="constant", fill_value="desconhecido")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),            # categoria nova no futuro não quebra
    ])
    return ColumnTransformer([
        ("num", numericas, NUMERICAS),
        ("cat", categoricas, CATEGORICAS),
        ("bin", "passthrough", BINARIAS),
    ])


def carregar_e_dividir(caminho=DADOS / "criancas.csv", tamanho_teste=0.2):
    """Passo 6 - lê o arquivo base, trata, separa o target e divide em treino e teste."""
    from sklearn.model_selection import train_test_split

    bruto = pd.read_csv(caminho)
    bruto = bruto.drop_duplicates()                       # remove os cadastros repetidos
    dados = preparar(bruto)

    X = dados.drop(columns=[TARGET])                      # X: as características (entrada)
    y = dados[TARGET]                                     # y: o target (a resposta)
    return train_test_split(X, y, test_size=tamanho_teste,
                            stratify=y,                   # mantém a mesma proporção de 0 e 1 nos dois lados
                            random_state=42)              # divisão sempre igual