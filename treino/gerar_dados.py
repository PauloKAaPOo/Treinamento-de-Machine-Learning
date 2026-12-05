"""
Passo 3 - Cria o conjunto de dados do projeto.

Gera três arquivos na pasta dados/:
  - criancas.csv         : 500 linhas de cartinhas JÁ ENCERRADAS (com a resposta 'recebeu_presente')
  - padrinhos.csv        : 500 linhas de padrinhos, independentes das crianças
  - novas_cartinhas.csv  : 30 cartinhas que acabaram de chegar (SEM a resposta)

Os dados têm, de propósito, os problemas que aparecem na vida real:
campos vazios, linhas duplicadas, valores digitados errado e uma coluna
que "entrega a resposta" (vazamento). O Passo 5 ensina a tratar cada um.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # deixa as pastas do projeto importáveis

import numpy as np
import pandas as pd

from constantes import BAIRROS, DADOS, HOBBIES, INTERESSES, NOMES, PRESENTES, PROFISSOES

SEED = 42                                   # mesma semente = mesmos dados para todo o grupo
rng = np.random.default_rng(SEED)


def talvez(valor, chance_vazio):
    """Devolve o valor ou vazio (NaN), para simular quem não preencheu o campo."""
    return np.nan if rng.random() < chance_vazio else valor


def gerar_crianca(i):
    idade = int(rng.integers(3, 15))
    escreveu_carta = rng.random() < 0.85
    tem_pedido = rng.random() < 0.88
    interesses = "|".join(rng.choice(INTERESSES, size=rng.integers(1, 4), replace=False))
    interesses = talvez(interesses, 0.25)                    # 25% não informaram os gostos
    categoria = presente = valor = np.nan
    if tem_pedido:
        categoria = (interesses.split("|")[0] if isinstance(interesses, str)
                     else rng.choice(INTERESSES))
        presente, preco = PRESENTES[categoria][rng.integers(len(PRESENTES[categoria]))]
        valor = round(preco * rng.uniform(0.9, 1.2), 2)
        valor = talvez(valor, 0.05)                         # 5% sem valor estimado
    texto = (f"Querido Papai Noel, eu queria {presente.lower() if isinstance(presente, str) else 'um presente'}."
             if escreveu_carta else np.nan)
    return {
        "crianca_id": i,
        "primeiro_nome": rng.choice(NOMES),
        "idade": talvez(idade, 0.03),
        "genero": talvez(rng.choice(["M", "F"]), 0.02),
        "bairro_instituicao": rng.choice(BAIRROS),
        "escreveu_carta": "Sim" if escreveu_carta else "Não",
        "texto_carta": texto,
        "presente_pedido": presente,
        "categoria_pedido": categoria,
        "valor_estimado": valor,
        "interesses": interesses,
        "dias_esperando": int(rng.integers(0, 121)),
    }


def chance_de_receber(c):
    """Comportamento simulado dos padrinhos. Nenhum fator decide sozinho."""
    idade = c["idade"] if not pd.isna(c["idade"]) else 8
    valor = c["valor_estimado"] if not pd.isna(c["valor_estimado"]) else 120
    z = (-1.5
         - 0.12 * (idade - 8)                                 # crianças mais velhas recebem menos
         + 0.9 * (not pd.isna(c["presente_pedido"]))          # pedido claro ajuda muito
         - 0.006 * (valor - 100)                              # presente caro atrapalha
         + 0.5 * (not pd.isna(c["interesses"]))               # gostos informados ajudam
         + 0.4 * (c["escreveu_carta"] == "Sim")               # carta escrita comove
         + (0.9 if c["dias_esperando"] > 45 else 0)           # o sistema prioriza quem espera muito
         + rng.normal(0, 0.7))                                # ruído: pessoas são imprevisíveis
    return 1 / (1 + np.exp(-z))                               # sigmoide: transforma em 0..1


def gerar_criancas(n=500):
    linhas = [gerar_crianca(i) for i in range(1, n - 4)]      # 495 únicas
    df = pd.DataFrame(linhas)
    df["recebeu_presente"] = [int(rng.random() < chance_de_receber(c)) for _, c in df.iterrows()]
    # VAZAMENTO de propósito: só existe padrinho_id para quem JÁ recebeu
    df["padrinho_id"] = [int(rng.integers(1, 501)) if r == 1 else np.nan for r in df["recebeu_presente"]]
    # 3 valores digitados errado (um zero a mais)
    erros = rng.choice(df[df["valor_estimado"].notna()].index, 3, replace=False)
    df.loc[erros, "valor_estimado"] = df.loc[erros, "valor_estimado"] * 10
    # 5 linhas duplicadas (cadastro repetido) para completar 500
    df = pd.concat([df, df.sample(5, random_state=SEED)], ignore_index=True)
    return df


def gerar_padrinhos(n=500):
    linhas = []
    for i in range(1, n - 4):
        tem_filhos = rng.random() < 0.6
        qtd = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15])) if tem_filhos else 0
        detalhes = "; ".join(
            f"{rng.integers(1, 16)}-{rng.choice(['M', 'F'])}-{rng.choice(INTERESSES)}" for _ in range(qtd)
        ) if tem_filhos else np.nan
        linhas.append({
            "padrinho_id": i,
            "idade": talvez(int(rng.integers(20, 70)), 0.05),
            "genero": rng.choice(["M", "F"]),
            "bairro": talvez(rng.choice(BAIRROS), 0.05),
            "profissao": talvez(rng.choice(PROFISSOES), 0.30),
            "hobbies": talvez(", ".join(rng.choice(HOBBIES, size=rng.integers(1, 4), replace=False)), 0.35),
            "tem_filhos": "Sim" if tem_filhos else "Não",
            # quem tem filhos às vezes não diz quantos, e às vezes não dá os detalhes
            "qtd_filhos": talvez(qtd, 0.20) if tem_filhos else 0,
            "detalhes_filhos": talvez(detalhes, 0.40) if tem_filhos else np.nan,
            "orcamento_medio": talvez(float(rng.choice([50, 100, 150, 200, 300])), 0.10),
        })
    df = pd.DataFrame(linhas)
    return pd.concat([df, df.sample(5, random_state=SEED)], ignore_index=True)   # 5 duplicados


def gerar_novas(n=30):
    df = pd.DataFrame([gerar_crianca(1000 + i) for i in range(1, n + 1)])
    return df                                                  # sem 'recebeu_presente': é o que queremos prever


if __name__ == "__main__":
    #nascida_do_vento = Criancas
    nascida_do_vento = gerar_criancas()
    #bom_Samaritano = padrinho
    bom_Samaritano = gerar_padrinhos()
    novas = gerar_novas()
    nascida_do_vento.to_csv(DADOS / "criancas.csv", index=False)
    bom_Samaritano.to_csv(DADOS / "padrinhos.csv", index=False)
    novas.to_csv(DADOS / "novas_cartinhas.csv", index=False)
    print(f"criancas.csv: {len(nascida_do_vento)} linhas | padrinhos.csv: {len(bom_Samaritano)} linhas | "
          f"novas_cartinhas.csv: {len(novas)} linhas")
    print(f"crianças que receberam presente: {nascida_do_vento['recebeu_presente'].mean():.1%}")