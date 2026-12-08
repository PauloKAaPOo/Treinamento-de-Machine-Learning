"""
Passo 1 - Cria os dados de treino (fictícios) na pasta dados/:
  - criancas.csv        : 500 cartinhas JÁ ENCERRADAS, com a resposta 'recebeu_presente'
  - padrinhos.csv       : 500 padrinhos (só o que o sistema usa: bairro, hobbies, filhos e valor)
  - novas_cartinhas.csv : 30 cartinhas que acabaram de chegar, SEM a resposta

Os dados vêm com os problemas da vida real, de propósito: campos vazios, linhas duplicadas,
valores digitados errado e uma coluna que entrega a resposta (vazamento). O preparar.py trata cada um.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # deixa as pastas do projeto importáveis

import numpy as np
import pandas as pd

from constantes import BAIRROS, DADOS, ESPERA_MAXIMA, HOBBIES, IDADE_MAX, IDADE_MIN, INTERESSES, NOMES, PRESENTES

SEMENTE = 42                                  # número do sorteio: mesma semente = mesmos dados para o grupo
rng = np.random.default_rng(SEMENTE)


def talvez(valor, chance_vazio):
    """Devolve o valor ou vazio (NaN), para simular quem não preencheu o campo."""
    return np.nan if rng.random() < chance_vazio else valor


def gerar_crianca(i):
    escreveu_carta = rng.random() < 0.85
    interesses = talvez("|".join(rng.choice(INTERESSES, size=rng.integers(1, 4), replace=False)), 0.25)
    presente = categoria = valor = np.nan
    if rng.random() < 0.88:                                           # 88% fizeram um pedido
        categoria = interesses.split("|")[0] if isinstance(interesses, str) else rng.choice(INTERESSES)
        presente, preco = PRESENTES[categoria][rng.integers(len(PRESENTES[categoria]))]
        valor = talvez(round(preco * rng.uniform(0.9, 1.2), 2), 0.05)
    return {
        "crianca_id": i,
        "primeiro_nome": rng.choice(NOMES),
        "idade": talvez(int(rng.integers(IDADE_MIN, IDADE_MAX + 1)), 0.03),   # +1: a idade máxima entra
        "genero": talvez(rng.choice(["M", "F"]), 0.02),              # fica no cadastro, mas o modelo não usa
        "bairro_instituicao": rng.choice(BAIRROS),
        "escreveu_carta": "Sim" if escreveu_carta else "Não",
        "texto_carta": (f"Querido Papai Noel, eu queria {presente.lower() if isinstance(presente, str) else 'um presente'}."
                        if escreveu_carta else np.nan),
        "presente_pedido": presente,
        "categoria_pedido": categoria,
        "valor_estimado": valor,
        "interesses": interesses,
        "dias_esperando": int(rng.integers(0, ESPERA_MAXIMA + 1)),   # usado só pela regra dos dias
    }


def chance_de_receber(c):
    """REGRA ESCONDIDA: o que faz uma criança receber presente. É o que o modelo de risco precisa descobrir.
    A espera NÃO entra aqui: ela é tratada pela regra dos dias do sistema (recomendar.py)."""
    idade = c["idade"] if not pd.isna(c["idade"]) else 8
    valor = c["valor_estimado"] if not pd.isna(c["valor_estimado"]) else 120
    z = (-0.9
         - 0.12 * (idade - 8)                                 # crianças mais velhas recebem menos
         + 0.9 * (not pd.isna(c["presente_pedido"]))          # pedido claro ajuda muito
         - 0.006 * (valor - 100)                              # presente caro atrapalha
         + 0.5 * (not pd.isna(c["interesses"]))               # gostos informados ajudam
         + 0.4 * (c["escreveu_carta"] == "Sim")               # carta escrita comove
         + rng.normal(0, 0.7))                                # ruído: pessoas são imprevisíveis
    return 1 / (1 + np.exp(-z))                               # sigmoide: transforma em chance de 0 a 1


def gerar_criancas(n=500):
    df = pd.DataFrame([gerar_crianca(i) for i in range(1, n - 4)])                      # 495 únicas
    df["recebeu_presente"] = [int(rng.random() < chance_de_receber(c)) for _, c in df.iterrows()]
    # VAZAMENTO de propósito: só existe padrinho_id para quem JÁ recebeu
    df["padrinho_id"] = [int(rng.integers(1, 501)) if r else np.nan for r in df["recebeu_presente"]]
    # 3 valores digitados errado (um zero a mais)
    erros = rng.choice(df[df["valor_estimado"].notna()].index, 3, replace=False)
    df.loc[erros, "valor_estimado"] *= 10
    return pd.concat([df, df.sample(5, random_state=SEMENTE)], ignore_index=True)       # + 5 duplicadas


def gerar_padrinhos(n=500):
    linhas = []
    for i in range(1, n - 4):
        qtd = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15])) if rng.random() < 0.6 else 0
        detalhes = "; ".join(f"{rng.integers(1, 18)}-{rng.choice(['M', 'F'])}-{rng.choice(INTERESSES)}"
                             for _ in range(qtd)) or np.nan          # formato: idade-sexo-gosto
        linhas.append({
            "padrinho_id": i,
            "bairro": talvez(rng.choice(BAIRROS), 0.05),
            "hobbies": talvez(", ".join(rng.choice(HOBBIES, size=rng.integers(1, 4), replace=False)), 0.35),
            "tem_filhos": "Sim" if qtd else "Não",
            "qtd_filhos": talvez(qtd, 0.20) if qtd else 0,                   # às vezes não diz quantos
            "detalhes_filhos": talvez(detalhes, 0.40) if qtd else np.nan,    # e às vezes não dá detalhes
            "orcamento_medio": talvez(float(rng.choice([50, 100, 150, 200, 300])), 0.10),
        })
    df = pd.DataFrame(linhas)
    return pd.concat([df, df.sample(5, random_state=SEMENTE)], ignore_index=True)       # + 5 duplicados


def gerar_novas(n=30):
    """Cartinhas novas: sem 'recebeu_presente', porque é isso que o sistema quer prever."""
    return pd.DataFrame([gerar_crianca(1000 + i) for i in range(1, n + 1)])


if __name__ == "__main__":
    criancas, padrinhos, novas = gerar_criancas(), gerar_padrinhos(), gerar_novas()
    criancas.to_csv(DADOS / "criancas.csv", index=False)
    padrinhos.to_csv(DADOS / "padrinhos.csv", index=False)
    novas.to_csv(DADOS / "novas_cartinhas.csv", index=False)
    print(f"criancas.csv: {len(criancas)} linhas | padrinhos.csv: {len(padrinhos)} linhas | "
          f"novas_cartinhas.csv: {len(novas)} linhas")
    print(f"crianças que receberam presente: {criancas['recebeu_presente'].mean():.1%}")
