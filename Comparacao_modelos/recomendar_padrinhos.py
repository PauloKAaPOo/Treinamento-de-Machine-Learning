"""
PASSO 6 - Recomendar padrinhos para um PEDIDO NOVO, usando o modelo salvo no Passo 5.

  1. você digita o pedido de uma criança (idade, bairro, gostos, presente...);
  2. o sistema monta um par com CADA padrinho cadastrado e calcula as features;
  3. REGRA: só ficam os padrinhos que conseguem pagar o presente;
  4. o modelo dá a chance de cada um aceitar;
  5. mostra os 3 mais indicados, com o motivo de cada um.

Rode com:  python recomendar_padrinhos.py      (depois de rodar o treinar_final.py)
"""
import joblib
import pandas as pd

from gerar_dataset_supervisionado import BAIRROS, INTERESSES, PRESENTES, calcular_features
from preparar_dados import ARQUIVO, MODELO_FINAL

TOP = 3                                                    # quantos padrinhos mostrar
MAX_GOSTOS = 3                                             # gostos por criança (igual ao treino)

salvo = joblib.load(MODELO_FINAL)                         # modelo/modelo_final.joblib
modelo, FEATURES = salvo["modelo"], salvo["features"]

# Cadastro de padrinhos: os padrinhos que aparecem no dataset, uma linha por padrinho
COLUNAS_PADRINHO = ["padrinho_id", "idade_padrinho", "profissao", "bairro_padrinho", "interesses_padrinho",
                    "qtd_filhos", "idades_filhos", "interesses_filhos", "faixa_etaria_preferida",
                    "orcamento", "apadrinhamentos_anteriores"]
PADRINHOS = pd.read_csv(ARQUIVO)[COLUNAS_PADRINHO].drop_duplicates("padrinho_id").reset_index(drop=True)


# ----------------------------------------------------------------------
# Entrada de dados (só aceita respostas válidas)
# ----------------------------------------------------------------------
def escolher(pergunta, opcoes, varias=False, maximo=None):
    """Mostra uma lista numerada. Com varias=True aceita vários números (até 'maximo')."""
    print(pergunta)
    for n, opcao in enumerate(opcoes, 1):
        print(f"  {n:2}. {opcao}")
    while True:
        texto = f"Números separados por vírgula (até {maximo}): " if varias and maximo else \
                "Números separados por vírgula: " if varias else "Número: "
        resposta = input(texto).replace(" ", "")
        numeros = list(dict.fromkeys(resposta.split(","))) if varias else [resposta]   # sem repetidos
        if not all(n.isdigit() and 1 <= int(n) <= len(opcoes) for n in numeros):
            print("Resposta inválida, tente de novo.")
        elif maximo and len(numeros) > maximo:
            print(f"Escolha no máximo {maximo}.")
        else:
            escolhidos = [opcoes[int(n) - 1] for n in numeros]
            return escolhidos if varias else escolhidos[0]


def numero(pergunta, minimo, maximo, padrao):
    while True:
        resposta = input(f"{pergunta} [{padrao}]: ").strip().replace(",", ".") or str(padrao)
        try:
            valor = float(resposta)
            if minimo <= valor <= maximo:
                return valor
        except ValueError:
            pass
        print(f"Digite um número de {minimo} a {maximo}.")


def cadastrar_pedido():
    print("\n=== Novo pedido de criança ===")
    idade = int(numero("Idade da criança", 3, 17, 8))
    bairro = escolher("\nBairro da instituição:", BAIRROS)
    # REGRA: até 3 gostos, como nos dados de treino (com mais, todo padrinho "combinaria")
    gostos = escolher("\nDo que a criança gosta?", INTERESSES, varias=True, maximo=MAX_GOSTOS)
    lista = [(categoria, nome, preco) for categoria in gostos for nome, preco in PRESENTES[categoria]]
    escolha = escolher("\nQual presente ela pediu?", [f"{nome} ({categoria}, ~R$ {preco})" for categoria, nome, preco in lista])
    categoria, presente, preco = lista[[f"{n} ({c}, ~R$ {p})" for c, n, p in lista].index(escolha)]
    valor = numero("Valor do presente (R$)", 1, 1000, preco)
    dias = int(numero("Há quantos dias espera um padrinho", 0, 365, 30))
    carta = escolher("\nEscreveu a carta?", ["Sim", "Não"]) == "Sim"
    return {"idade_crianca": idade, "bairro_instituicao": bairro, "interesses_crianca": "|".join(gostos),
            "presente_pedido": presente, "categoria_pedido": categoria, "valor_pedido": valor,
            "dias_esperando": dias, "escreveu_carta": int(carta)}


# ----------------------------------------------------------------------
# Recomendação
# ----------------------------------------------------------------------
def motivo(par):
    partes = []
    comuns = set(par["interesses_crianca"].split("|")) & set(par["interesses_padrinho"].split("|"))
    if comuns:
        partes.append("gosta de " + " e ".join(sorted(comuns)).replace("_", " ") + ", como a criança")
    if par["pedido_no_gosto_padrinho"] and not comuns:
        partes.append(f"o presente é de {par['categoria_pedido']}, algo que ele gosta")
    if par["filho_idade_proxima"]:
        partes.append(f"tem filho com idade parecida ({par['idades_filhos'].replace('|', ', ')} anos)")
    elif par["afinidade_filhos"] > 0:
        partes.append("os filhos têm gostos parecidos com os da criança")
    if par["mesmo_bairro"]:
        partes.append("mora no bairro da instituição")
    if par["idade_na_faixa_preferida"] and par["faixa_etaria_preferida"] != "qualquer":
        partes.append(f"prefere crianças de {par['faixa_etaria_preferida']} anos")
    if par["apadrinhamentos_anteriores"] >= 2:
        partes.append(f"já apadrinhou {par['apadrinhamentos_anteriores']} vezes")
    return "; ".join(partes) or "tem orçamento para o presente"


def recomendar(pedido, top=TOP):
    pares = PADRINHOS.assign(**pedido)                     # o pedido ao lado de CADA padrinho
    pares = calcular_features(pares)                       # as mesmas features do treino
    pares = pares[pares["cabe_no_orcamento"] == 1].copy()  # REGRA: só quem consegue pagar
    if pares.empty:
        return pares
    pares["chance_aceitar"] = modelo.predict_proba(pares[FEATURES])[:, 1]
    melhores = pares.sort_values("chance_aceitar", ascending=False).head(top).copy()
    melhores["motivo"] = melhores.apply(motivo, axis=1)
    return melhores


if __name__ == "__main__":
    print(f"{len(PADRINHOS)} padrinhos cadastrados.")
    while True:
        pedido = cadastrar_pedido()
        melhores = recomendar(pedido)
        print(f"\nPedido: criança de {pedido['idade_crianca']} anos, {pedido['bairro_instituicao']}, "
              f"gosta de {pedido['interesses_crianca'].replace('|', ', ')} | "
              f"{pedido['presente_pedido']} (R$ {pedido['valor_pedido']:.2f})")
        if melhores.empty:
            print("Nenhum padrinho cadastrado tem orçamento para esse presente. Avise a equipe da campanha.")
        else:
            print(f"\n=== {len(melhores)} padrinhos mais indicados ===")
            for posicao, (_, p) in enumerate(melhores.iterrows(), 1):
                print(f"{posicao}º  Padrinho {p['padrinho_id']} ({p['idade_padrinho']} anos, {p['profissao']}, "
                      f"{p['bairro_padrinho']}, orçamento R$ {p['orcamento']:.0f}) "
                      f"-> {p['chance_aceitar']:.0%} de chance de aceitar")
                print(f"     Por quê: {p['motivo']}.")
        if input("\nCadastrar outro pedido? (s/n) ").strip().lower() != "s":
            break