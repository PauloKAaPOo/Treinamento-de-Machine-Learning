"""
Passo 10 - Cria o histórico de sugestões: dados/pares.csv

Simula campanhas anteriores: cada padrinho recebeu 20 sugestões de cartinhas,
com o valor que ele queria gastar, e aceitou algumas. Cada linha é um PAR
(padrinho, criança) com a resposta 'aceitou' (1 ou 0).

Como antes, 'aceitou' é SORTEADO com uma chance que cresce com a afinidade,
mais um ruído. Nenhum fator decide sozinho, e o gênero não entra na conta.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # deixa as pastas do projeto importáveis

import numpy as np
import pandas as pd

from constantes import DADOS
from features_match import calcular_features_match

SEED = 7
rng = np.random.default_rng(SEED)

criancas = pd.read_csv(DADOS / "criancas.csv").drop_duplicates()
padrinhos = pd.read_csv(DADOS / "padrinhos.csv").drop_duplicates()

# Só entram cartinhas com pedido e valor: sem valor não dá para sugerir dentro do orçamento
criancas = criancas[criancas["valor_estimado"].between(1, 1000)]
colunas_crianca = ["crianca_id", "idade", "bairro_instituicao", "interesses", "valor_estimado"]
colunas_padrinho = ["padrinho_id", "bairro", "hobbies", "detalhes_filhos", "orcamento_medio"]

lotes = []
for _, padrinho in padrinhos[colunas_padrinho].iterrows():
    # quem não informou o orçamento usou um valor qualquer naquela campanha
    orcamento = padrinho["orcamento_medio"] if not pd.isna(padrinho["orcamento_medio"]) \
        else float(rng.choice([50, 100, 150, 200, 300]))
    sugeridas = criancas[colunas_crianca].sample(20, random_state=int(rng.integers(1_000_000)))
    lote = sugeridas.assign(**padrinho.to_dict(), orcamento=orcamento)
    lotes.append(lote)
pares = pd.concat(lotes, ignore_index=True)

feats = calcular_features_match(pares)
z = (-2.0
     + 2.4 * feats["afinidade_padrinho"]                  # gostos parecidos com os do padrinho
     + 1.5 * feats["afinidade_filhos"]                    # gostos parecidos com os dos filhos
     + 1.1 * feats["tem_filho_idade_proxima"]             # idade parecida com a de um filho
     + 0.8 * feats["mesmo_bairro"]                        # perto facilita a entrega
     - 2.5 * (feats["uso_orcamento"] > 1).astype(int)     # não cabe no valor: quase nunca aceita
     + rng.normal(0, 0.8, len(feats)))                    # ruído
pares["aceitou"] = (rng.random(len(pares)) < 1 / (1 + np.exp(-z))).astype(int)

pares.to_csv(DADOS / "pares.csv", index=False)
print(f"pares.csv: {len(pares)} linhas ({pares['padrinho_id'].nunique()} padrinhos x 20 sugestões)")
print(f"taxa de aceite: {pares['aceitou'].mean():.1%}")