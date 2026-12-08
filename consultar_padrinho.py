"""
Consulta de padrinho: cadastra um padrinho TEMPORÁRIO e mostra com quais crianças ele combina.

Serve para testar se os modelos respondem bem a uma entrada de dados digitada na hora.

  1. criar_cartinhas(): cria cartinhas com TODOS os campos preenchidos e já tratados
     (sem vazios, sem duplicatas, sem valores absurdos). Não precisa limpar nada.
  2. cadastrar_padrinho(): pede os dados do padrinho e VALIDA cada um; se digitar errado,
     explica e pergunta de novo. O padrinho fica só na memória: nada é salvo em arquivo.
  3. consultar(): mostra a lista de 20 cartinhas (com a regra dos dias de espera e o motivo
     das primeiras) e compara as sugestões com uma escolha ao acaso.

Rode com:  python consultar_padrinho.py
"""
import numpy as np
import pandas as pd

from constantes import (BAIRROS, DADOS, ESPERA_MAXIMA, HOBBIES, IDADE_MAX, IDADE_MIN, INTERESSES, NOMES,
                        PRESENTES, REGRAS_ESPERA)
from features_match import HOBBY_PARA_INTERESSE, hobbies_para_interesses, ler_filhos, normalizar
from recomendar import mostrar, recomendar

MENOR_FAIXA = min(dias for dias, _ in REGRAS_ESPERA)   # a partir de quantos dias a regra começa (hoje: 7)

SEMENTE = 2029                 # número do sorteio (não é um ano): mude para gerar outras crianças
QUANTIDADE = 150               # quantas cartinhas criar
DIAS_MIN = 0                   # menor tempo de espera sorteado (em dias)
DIAS_MAX = ESPERA_MAXIMA       # maior tempo de espera sorteado: a duração da campanha (constantes.py)


# ======================================================================
# 1. CARTINHAS COMPLETAS E TRATADAS
# ======================================================================
def criar_cartinhas(quantidade=QUANTIDADE, semente=SEMENTE):
    """Cria cartinhas com todos os campos preenchidos e confere se estão prontas para o modelo."""
    rng = np.random.default_rng(semente)
    linhas = []
    for i in range(1, quantidade + 1):
        interesses = list(rng.choice(INTERESSES, size=int(rng.integers(1, 4)), replace=False))
        categoria = interesses[0]                               # o pedido combina com o 1º gosto
        presente, preco = PRESENTES[categoria][int(rng.integers(len(PRESENTES[categoria])))]
        linhas.append({
            "crianca_id": 7000 + i,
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
            "dias_esperando": int(rng.integers(DIAS_MIN, DIAS_MAX + 1)),   # +1: o último valor entra
        })
    cartinhas = pd.DataFrame(linhas)

    # Conferência: se alguma regra falhar, o programa para e diz qual
    assert cartinhas.isna().sum().sum() == 0, "há campos vazios"
    assert not cartinhas.duplicated().any(), "há cartinhas duplicadas"
    assert cartinhas["idade"].between(IDADE_MIN, IDADE_MAX).all(), f"há idade fora de {IDADE_MIN} a {IDADE_MAX} anos"
    assert cartinhas["valor_estimado"].between(1, 1000).all(), "há valor fora de R$ 1 a R$ 1.000"
    assert cartinhas["bairro_instituicao"].isin(BAIRROS).all(), "há bairro desconhecido"
    return cartinhas


# ======================================================================
# 2. CADASTRO TEMPORÁRIO E VALIDADO DO PADRINHO
# ======================================================================
def perguntar(texto, padrao):
    resposta = input(f"{texto} [{padrao}]: ").strip()
    return resposta if resposta else str(padrao)


def perguntar_bairro():
    oficiais = {normalizar(b): b for b in BAIRROS}
    while True:
        resposta = perguntar("Bairro", "Renascença")
        if normalizar(resposta) in oficiais:
            return oficiais[normalizar(resposta)]
        print(f"  '{resposta}' não é um bairro atendido. Opções: {', '.join(BAIRROS)}")


def perguntar_hobbies():
    while True:
        resposta = perguntar("Hobbies, separados por vírgula", "futebol, corrida")
        itens = [h.strip() for h in resposta.split(",") if h.strip()]
        desconhecidos = [h for h in itens if normalizar(h) not in HOBBY_PARA_INTERESSE]
        if itens and not desconhecidos:
            if not hobbies_para_interesses(resposta):
                print("  Aviso: esses hobbies não têm categoria parecida com a das crianças; "
                      "a afinidade por gosto vai ficar zerada.")
            return ", ".join(itens)
        print(f"  Não reconheci: {', '.join(desconhecidos) or '(nada digitado)'}. "
              f"Use, por exemplo: {', '.join(HOBBIES)}")


def perguntar_inteiro(texto, padrao, minimo, maximo):
    while True:
        resposta = perguntar(texto, padrao)
        if resposta.isdigit() and minimo <= int(resposta) <= maximo:
            return int(resposta)
        print(f"  Digite um número inteiro de {minimo} a {maximo}.")


def perguntar_filhos():
    """Pergunta filho por filho, para o texto 'idade-sexo-interesse' sair sempre no formato certo."""
    quantidade = perguntar_inteiro("Quantos filhos?", 0, 0, 10)
    if quantidade == 0:
        return "nenhum"
    filhos = []
    for n in range(1, quantidade + 1):
        idade = perguntar_inteiro(f"  Idade do filho {n}", 8, 0, 17)
        while (sexo := perguntar(f"  Sexo do filho {n} (M/F)", "M").upper()) not in ("M", "F"):
            print("  Digite M ou F.")
        while (gosto := normalizar(perguntar(f"  Do que o filho {n} gosta? ({', '.join(INTERESSES)})",
                                             "esporte"))) not in INTERESSES:
            print(f"  Escolha um destes: {', '.join(INTERESSES)}")
        filhos.append(f"{idade}-{sexo}-{gosto}")
    return "; ".join(filhos)


def perguntar_valor():
    while True:
        resposta = perguntar("Quanto quer gastar (R$)", 200).replace(",", ".")
        try:
            valor = float(resposta)
            if valor > 0:
                return valor
        except ValueError:
            pass
        print("  Digite um valor maior que zero, por exemplo 150 ou 99,90.")


def cadastrar_padrinho():
    print("\nCadastro TEMPORÁRIO do padrinho (Enter aceita o valor entre colchetes)")
    return {
        "padrinho_id": "temporario",
        "bairro": perguntar_bairro(),
        "hobbies": perguntar_hobbies(),
        "detalhes_filhos": perguntar_filhos(),
        "orcamento": perguntar_valor(),
    }


# ======================================================================
# 3. RESULTADO
# ======================================================================
def consultar(padrinho, cartinhas):
    # O modelo foi treinado com "sem filhos" = vazio. Só aqui dentro o "nenhum" vira isso;
    # o cadastro e as cartinhas continuam todos preenchidos.
    para_modelo = dict(padrinho)
    if para_modelo["detalhes_filhos"] == "nenhum":
        para_modelo["detalhes_filhos"] = None

    if (cartinhas["valor_estimado"] > padrinho["orcamento"]).all():
        print("\nNenhuma cartinha cabe nesse valor. O presente mais barato custa "
              f"R$ {cartinhas['valor_estimado'].min():.2f}.")
        return

    # 3a. A lista que o padrinho vê (modelos + regras de negócio + regra dos dias)
    sugestoes = mostrar(para_modelo, padrinho["orcamento"], cartinhas)

    # 3b. Prova: as sugestões x a mesma quantidade sorteada entre TODAS as que cabem no valor.
    #     Pedimos ao recomendar() a lista inteira (tamanho = todas), para ter a afinidade e a
    #     prioridade calculadas para todas as cartinhas que cabem.
    todas, _ = recomendar(para_modelo, padrinho["orcamento"], cartinhas, tamanho=len(cartinhas))
    acaso = todas.sample(len(sugestoes), random_state=1)

    _, gostos_filhos = ler_filhos(para_modelo["detalhes_filhos"])
    gostos = hobbies_para_interesses(padrinho["hobbies"]) | gostos_filhos

    def linha(nome, grupo):
        combina = grupo["interesses"].apply(lambda t: bool(set(t.split("|")) & gostos)).mean()
        bairro = (grupo["bairro_instituicao"] == padrinho["bairro"]).mean()
        esperando = (grupo["dias_esperando"] > MENOR_FAIXA).mean()
        print(f" {nome:<28}{combina:>10.0%}{bairro:>10.0%}{esperando:>12.0%}"
              f"{grupo['afinidade'].mean():>12.0f}{grupo['prioridade'].mean():>12.0f}")

    print("\n O SISTEMA ESCOLHE MELHOR QUE O ACASO?")
    print(f" {'':<28}{'Gostos em':>10}{'No seu':>10}{'Esperando':>12}{'Afinidade':>12}{'Prioridade':>12}")
    print(f" {'':<28}{'comum':>10}{'bairro':>10}{f'+{MENOR_FAIXA} dias':>12}{'média':>12}{'média':>12}")
    print(" " + "─" * 84)
    linha(f"Sistema ({len(sugestoes)} sugeridas)", sugestoes)
    linha(f"Acaso ({len(acaso)} sorteadas)", acaso)
    linha(f"Todas que cabem ({len(todas)})", todas)
    print(" " + "─" * 84)


if __name__ == "__main__":
    cartinhas = criar_cartinhas()
    cartinhas.to_csv(DADOS / "consulta_cartinhas.csv", index=False)       # para conferir no Excel/VS Code
    print(f"\n{len(cartinhas)} cartinhas completas e tratadas criadas (semente do sorteio: {SEMENTE}, "
          f"espera de {DIAS_MIN} a {DIAS_MAX} dias): 0 campos vazios, 0 duplicadas, idades e valores dentro dos limites.")
    while True:
        consultar(cadastrar_padrinho(), cartinhas)        # o padrinho some ao fim da consulta
        if perguntar("\nConsultar outro padrinho? (s/n)", "n").lower() != "s":
            break
    print("Fim. Nenhum padrinho foi salvo.")