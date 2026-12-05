"""
PASSO 1 - Preparar os dados para os modelos.

Este arquivo é usado pelos próximos passos (regressao.py, classificacao.py...).
Rodando ele sozinho, você vê um resumo do que foi preparado:

    python preparar_dados.py

O que ele faz:
  1. lê o CSV gerado pelo gerar_dataset_supervisionado.py;
  2. escolhe as colunas de ENTRADA (features) e separa as de RESPOSTA (targets);
  3. divide em treino (80%) e teste (20%) POR PEDIDO.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# ---------- Onde ficam os arquivos (calculado a partir desta pasta: funciona de qualquer lugar) ----------
PASTA = Path(__file__).resolve().parent
ARQUIVO = PASTA / "dataset_padrinho_ideal.csv"           # criado pelo gerar_dataset_supervisionado.py
IMAGENS = PASTA / "imagens"                                # todos os gráficos
MODELO_FINAL = PASTA / "modelo" / "modelo_final.joblib"    # o modelo salvo no Passo 5
IMAGENS.mkdir(exist_ok=True)
MODELO_FINAL.parent.mkdir(exist_ok=True)

# Colunas de ENTRADA: só números que o modelo pode usar para decidir
FEATURES = [
    # sobre o par (o quanto combinam)
    "afinidade_gostos", "pedido_no_gosto_padrinho", "afinidade_filhos", "menor_diferenca_idade_filho",
    "filho_idade_proxima", "mesmo_bairro", "idade_na_faixa_preferida", "uso_orcamento", "cabe_no_orcamento",
    # sobre a criança e o pedido
    "idade_crianca", "valor_pedido", "dias_esperando", "escreveu_carta",
    # sobre o padrinho
    "idade_padrinho", "orcamento", "qtd_filhos", "apadrinhamentos_anteriores",
]

# Colunas de RESPOSTA: nunca entram como feature (seria entregar a resposta ao modelo)
TARGET_REGRESSAO = "compatibilidade"      # número de 0 a 100
TARGET_CLASSIFICACAO = "aceitou"          # 0 ou 1
GABARITO_IDEAL = "padrinho_ideal"         # 1 = melhor candidato do pedido (usado no Passo 4)


def carregar_e_dividir(arquivo=ARQUIVO, tamanho_teste=0.2, semente=42):
    """Devolve (treino, teste): duas tabelas com todas as colunas, separadas por pedido."""
    dados = pd.read_csv(arquivo)

    # Divisão POR PEDIDO: os 10 candidatos de um pedido ficam todos no treino ou todos no teste.
    # Se um pedido aparecesse nos dois lados, o modelo "já teria visto" a criança e a nota do
    # teste ficaria melhor do que a realidade.
    divisor = GroupShuffleSplit(n_splits=1, test_size=tamanho_teste, random_state=semente)
    idx_treino, idx_teste = next(divisor.split(dados, groups=dados["pedido_id"]))
    return dados.iloc[idx_treino], dados.iloc[idx_teste]


if __name__ == "__main__":
    treino, teste = carregar_e_dividir()

    print(f"Treino: {len(treino)} linhas ({treino['pedido_id'].nunique()} pedidos)")
    print(f"Teste:  {len(teste)} linhas ({teste['pedido_id'].nunique()} pedidos)")
    em_comum = set(treino["pedido_id"]) & set(teste["pedido_id"])
    print(f"Pedidos nos dois lados: {len(em_comum)}  (tem que ser 0)")

    print(f"\n{len(FEATURES)} features de entrada:")
    print(treino[FEATURES].describe().T[["mean", "min", "max"]].round(2))

    print(f"\nTarget da REGRESSÃO ({TARGET_REGRESSAO}): média {treino[TARGET_REGRESSAO].mean():.1f}, "
          f"de {treino[TARGET_REGRESSAO].min()} a {treino[TARGET_REGRESSAO].max()}")
    print(f"Target da CLASSIFICAÇÃO ({TARGET_CLASSIFICACAO}): "
          f"{treino[TARGET_CLASSIFICACAO].mean():.1%} de 1 (aceitou) no treino, "
          f"{teste[TARGET_CLASSIFICACAO].mean():.1%} no teste")