"""
Passo 12 - Motor de recomendação: monta a lista de cartinhas que o PADRINHO vê.

  1. REGRA: só entram cartinhas cujo presente cabe no valor que o padrinho quer gastar.
  2. Modelo de RISCO (Random Forest): chance da criança receber -> PRIORIDADE (0 a 100).
  3. Modelo de MATCH (Regressão Logística): quanto a criança combina com ESTE padrinho -> AFINIDADE.
     A afinidade é uma PONTUAÇÃO de 0 a 100 para ordenar as cartinhas, e não a chance real de aceitar:
     o modelo foi treinado com class_weight="balanced", que deixa os números mais altos sem mudar a ordem.
  4. NOTA = 70% afinidade + 30% prioridade  ->  ranking das 20 cartinhas mais indicadas.
  5. REGRA DOS DIAS DE ESPERA: crianças esperando há muito tempo SOBEM no ranking,
     desde que COMBINEM com o padrinho (pelo menos 1 gosto em comum com ele ou com os filhos):
        mais de  7 dias -> garantida entre as 10 primeiras
        mais de 14 dias -> garantida entre as  5 primeiras
        mais de 21 dias -> aparece em 1º lugar
     (as faixas e a duração da campanha ficam no constantes.py: REGRAS_ESPERA e ESPERA_MAXIMA)
     LIMITE DE PROMOVIDAS, para a lista não virar só "crianças esperando":
        no máximo 1 entre as 5 primeiras, 2 entre as 10 primeiras e 5 nas 20.
     Se a posição garantida já estiver cheia, a criança fica na próxima posição permitida
     (por exemplo, a 2ª criança com mais de 14 dias vai para o top 10; as seguintes, para o top 20).
     Escolhemos primeiro as da faixa mais alta (mais de 21 dias, depois 14, depois 7) e,
     dentro da mesma faixa, as que MAIS combinam com o padrinho (maior nota).
     Uma criança que já está bem colocada pela própria nota não é "promovida": fica onde está.
     PROTEÇÃO: quem tem mais de 14 dias e já está no top 5 pela própria nota não é empurrado para
     fora dele por outra criança da mesma faixa. Mas quem passou de 21 dias tem preferência:
     vai para o 1º lugar para receber logo o presente, mesmo que isso empurre alguém da faixa de 14.
  6. Cada cartinha vem com o MOTIVO da sugestão.
"""
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from constantes import DADOS, ESPERA_MAXIMA, GRAFICOS, MODELO_MATCH, MODELO_RISCO, REGRAS_ESPERA
from features_match import FEATURES_MATCH, calcular_features_match, hobbies_para_interesses, ler_filhos
from preparar import VALOR_MAXIMO, preparar

modelo_risco = joblib.load(MODELO_RISCO)
modelo_match = joblib.load(MODELO_MATCH)

# ---------- Regras de negócio (mude aqui, num lugar só) ----------
PESO_AFINIDADE = 0.7          # quanto vale combinar com o padrinho
PESO_PRIORIDADE = 0.3         # quanto vale estar em risco / esperando
TAMANHO_LISTA = 20            # quantas cartinhas o padrinho vê
LIMITE_PROMOVIDAS = [         # (nas N primeiras, no máximo X promovidas pela regra dos dias)
    (5, 1),
    (10, 2),
    (20, 5),
]
# REGRAS_ESPERA (faixas da regra dos dias) e ESPERA_MAXIMA ficam no constantes.py


# ----------------------------------------------------------------------
# Notas
# ----------------------------------------------------------------------
def calcular_prioridade(cartinhas):
    """60% risco (pouca chance de receber) + 40% tempo de espera (0 a 100, proporcional à campanha)."""
    chance = modelo_risco.predict_proba(preparar(cartinhas))[:, 1] * 100
    espera = (cartinhas["dias_esperando"].clip(upper=ESPERA_MAXIMA) / ESPERA_MAXIMA) * 100
    return chance, 0.6 * (100 - chance) + 0.4 * espera


def combina_com_padrinho(linha):
    """REGRA: pelo menos 1 gosto em comum com o padrinho OU com os filhos dele."""
    gostos_crianca = set(str(linha["interesses"]).split("|"))
    gostos_padrinho = hobbies_para_interesses(linha["hobbies"])
    _, gostos_filhos = ler_filhos(linha["detalhes_filhos"])
    return bool(gostos_crianca & (gostos_padrinho | gostos_filhos))


def posicao_garantida(dias):
    """Devolve até qual posição a criança tem direito pela espera (None = sem direito)."""
    if pd.isna(dias):
        return None
    for minimo, posicao in REGRAS_ESPERA:
        if dias > minimo:
            return posicao
    return None


def reais(valor):
    """1234.5 -> 'R$ 1.234,50' (formato brasileiro)."""
    return "R$ " + f"{valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


# ----------------------------------------------------------------------
# Regra dos dias: promover quem espera há muito tempo
# ----------------------------------------------------------------------
def montar_ordem(ranking, vagas, tamanho):
    """
    Monta a lista final: cada criança promovida ocupa a sua vaga (posição fixa);
    as outras posições são preenchidas pela ordem normal da nota.
    vagas = {posição: índice da criança promovida}
    """
    demais = iter(i for i in ranking.index if i not in vagas.values())
    return [vagas[p] if p in vagas else next(demais) for p in range(1, min(tamanho, len(ranking)) + 1)]


def vagas_validas(ranking, vagas, protegidas, tamanho, limite_da_candidata):
    """
    Confere as regras:
      - limites de promovidas (1 no top 5, 2 no top 10, 5 no top 20);
      - quem está na faixa do top 5 (mais de 14 dias) e já estava dentro da posição garantida pela própria
        nota não pode ser empurrado para fora dela por uma criança da MESMA faixa ou de faixa menor.
        (Quem está na faixa do 1º lugar - limite 1 - pode empurrar quem está na faixa do top 5 - limite 5.)
    """
    for top, maximo in LIMITE_PROMOVIDAS:
        if sum(1 for p in vagas if p <= top) > maximo:
            return False
    posicao = {indice: n + 1 for n, indice in enumerate(montar_ordem(ranking, vagas, tamanho))}
    return all(posicao.get(i, tamanho + 1) <= limite for i, limite in protegidas.items()
               if limite <= limite_da_candidata)


def aplicar_regra_dos_dias(ranking, tamanho=TAMANHO_LISTA):
    """
    Recebe TODAS as candidatas já ordenadas pela nota e devolve a lista final (tamanho cartinhas).
    A promoção só SOBE a criança: nunca a coloca abaixo da posição que ela já teria pela nota.
    """
    ranking = ranking.reset_index(drop=True)
    ranking["posicao_pela_nota"] = ranking.index + 1
    # CORREÇÃO: .astype(float) transforma os None em NaN. Sem isso, quando NENHUMA criança tem
    # direito pela espera, a coluna fica só com None e a comparação "posição <= limite" dá erro.
    ranking["limite"] = ranking["dias_esperando"].map(posicao_garantida).astype(float)
    tem_direito = ranking["limite"].notna() & ranking["combina"]

    # Quem está na faixa do top 5 ou do 1º lugar e JÁ está dentro da posição garantida pela própria nota
    # fica PROTEGIDO: uma promovida da mesma faixa não pode empurrá-lo para fora dela (ex.: quem já é o 1º
    # continua em 1º). Só a faixa do 1º lugar pode empurrar quem está na faixa do top 5.
    # (A faixa do top 10 não é protegida: muitas crianças do top 10 estão nela, e protegê-la
    #  travaria as vagas de prioridade do top 10.)
    ja_garantidas = ranking[tem_direito & (ranking["posicao_pela_nota"] <= ranking["limite"])
                            & (ranking["limite"] <= 5)]
    protegidas = {i: int(lim) for i, lim in ja_garantidas["limite"].items()}

    # Candidatas a promoção: têm direito e PRECISAM subir para alcançá-lo.
    # Faixa mais alta primeiro (limite 1, depois 5, depois 10); empate na faixa -> maior nota.
    candidatas = ranking[tem_direito & (ranking["posicao_pela_nota"] > ranking["limite"])]
    candidatas = candidatas.sort_values(["limite", "nota"], ascending=[True, False])

    vagas = {}                                   # posição -> índice da criança promovida
    maximo_total = LIMITE_PROMOVIDAS[-1][1]
    for indice, linha in candidatas.iterrows():
        if len(vagas) == maximo_total:
            break
        limite, pela_nota = int(linha["limite"]), int(linha["posicao_pela_nota"])
        # Ordem das tentativas:
        #   1) a posição garantida e, se não der, as de cima (ex.: 10º, 9º, 8º... para quem tem mais de 7 dias);
        #   2) se não couber dentro da garantia, as de baixo, uma a uma, sempre ACIMA da posição pela nota.
        tentativas = list(range(limite, 0, -1)) + list(range(limite + 1, min(pela_nota, tamanho + 1)))
        for posicao in tentativas:
            if posicao in vagas or posicao >= pela_nota:
                continue
            if vagas_validas(ranking, {**vagas, posicao: indice}, protegidas, tamanho, limite):
                vagas[posicao] = indice
                break

    lista = ranking.loc[montar_ordem(ranking, vagas, tamanho)].copy()
    lista["promovida"] = lista.index.isin(vagas.values())
    lista["posicao"] = range(1, len(lista) + 1)
    return lista.reset_index(drop=True)


def listar_motivos(linha):
    """Lista com os motivos da sugestão (usada no texto e na exibição em tópicos)."""
    motivos = []
    if linha["promovida"]:
        motivos.append(f"⏰ espera há {int(linha['dias_esperando'])} dias por um padrinho (prioridade)")
    comuns = set(str(linha["interesses"]).split("|")) & hobbies_para_interesses(linha["hobbies"])
    if comuns:
        motivos.append("gosta de " + " e ".join(sorted(comuns)).replace("_", " ") + ", como você")
    if linha["tem_filho_idade_proxima"]:
        motivos.append(f"tem {int(linha['idade'])} anos, idade parecida com a de um filho seu")
    elif linha["afinidade_filhos"] > 0:
        motivos.append("tem gostos parecidos com os dos seus filhos")
    if linha["mesmo_bairro"]:
        motivos.append("a instituição fica no seu bairro")
    if not linha["promovida"] and linha["dias_esperando"] > REGRAS_ESPERA[-1][0]:     # já está numa faixa da regra
        motivos.append(f"espera há {int(linha['dias_esperando'])} dias por um padrinho")
    motivos.append(f"o presente ({reais(linha['valor_estimado'])}) cabe no seu valor")
    return motivos


def justificar(linha):
    return "Sugerida porque " + "; ".join(listar_motivos(linha)) + "."


# ----------------------------------------------------------------------
# Recomendação
# ----------------------------------------------------------------------
def recomendar(padrinho, orcamento, cartinhas, tamanho=TAMANHO_LISTA):
    """Devolve (lista de até 'tamanho' cartinhas, quantidade de promovidas)."""
    # 1. REGRA: só cartinhas com valor conhecido, sem erro de digitação, que cabem no valor do padrinho
    candidatas = cartinhas[cartinhas["valor_estimado"].between(1, min(orcamento, VALOR_MAXIMO))].copy()
    if candidatas.empty:
        return candidatas, 0

    # 2. MODELO DE RISCO -> prioridade (0 a 100)
    candidatas["chance_receber"], candidatas["prioridade"] = calcular_prioridade(candidatas)

    # 3. MODELO DE MATCH -> pontuação de afinidade com este padrinho (0 a 100; serve para ORDENAR, não é %)
    for coluna in ["bairro", "hobbies", "detalhes_filhos"]:
        candidatas[coluna] = padrinho.get(coluna)
    candidatas["orcamento"] = orcamento
    candidatas = calcular_features_match(candidatas)
    candidatas["afinidade"] = modelo_match.predict_proba(candidatas[FEATURES_MATCH])[:, 1] * 100

    # 4. NOTA e ranking normal
    candidatas["nota"] = PESO_AFINIDADE * candidatas["afinidade"] + PESO_PRIORIDADE * candidatas["prioridade"]
    candidatas["combina"] = candidatas.apply(combina_com_padrinho, axis=1)
    ranking = candidatas.sort_values("nota", ascending=False)

    # 5. REGRA DOS DIAS e 6. motivo
    lista = aplicar_regra_dos_dias(ranking, tamanho)
    lista["justificativa"] = lista.apply(justificar, axis=1)
    return lista, int(lista["promovida"].sum())


def mostrar(padrinho, orcamento, cartinhas, detalhar=5):
    """Mostra a lista em 3 blocos: dados do padrinho, tabela das cartinhas e o porquê das primeiras."""
    largura = 104
    idades, _ = ler_filhos(padrinho.get("detalhes_filhos"))
    hobbies = padrinho.get("hobbies") if not pd.isna(padrinho.get("hobbies")) else "não informou"
    filhos = ", ".join(f"{i} anos" for i in idades) if idades else "sem detalhes"

    # ---------- 1. Quem é o padrinho ----------
    print("\n" + "═" * largura)
    print(f" PADRINHO {padrinho['padrinho_id']}")
    print(f" Bairro: {padrinho.get('bairro')}  |  Gostos: {hobbies}  |  Filhos: {filhos}  |  Valor: {reais(orcamento)}")
    print("═" * largura)

    lista, promovidas = recomendar(padrinho, orcamento, cartinhas)
    if lista.empty:
        print(" Nenhuma cartinha cabe nesse valor.")
        return lista

    # ---------- 2. Tabela com as cartinhas ----------
    print(f" {'Pos':>4}  {'':2} {'Criança':<11}{'Idade':>6}  {'Presente':<22}{'Valor':>12}"
          f"{'Nota':>7}{'Afinid.':>9}{'Prior.':>8}{'Espera':>9}")
    print(" " + "─" * (largura - 1))
    for _, s in lista.iterrows():
        idade = f"{int(s['idade'])}" if not pd.isna(s["idade"]) else "?"
        presente = s["presente_pedido"] if not pd.isna(s["presente_pedido"]) else "(não informado)"
        espera = f"{int(s['dias_esperando'])} d" if not pd.isna(s["dias_esperando"]) else "?"
        print(f" {s['posicao']:>3}º  {'⏰' if s['promovida'] else '  '} {s['primeiro_nome']:<11}{idade:>6}  "
              f"{presente[:21]:<22}{reais(s['valor_estimado']):>12}{s['nota']:>7.0f}{s['afinidade']:>9.0f}"
              f"{s['prioridade']:>8.0f}{espera:>9}")
    print(" " + "─" * (largura - 1))
    print(f" {len(lista)} cartinhas  |  ⏰ = {promovidas} promovida(s) pela regra dos dias de espera  |  "
          f"Nota = 70% afinidade + 30% prioridade (pontuações de 0 a 100)")

    # ---------- 3. Por que as primeiras foram sugeridas ----------
    destaque = lista[(lista["posicao"] <= detalhar) | lista["promovida"]]
    print(f"\n POR QUE ESSAS CARTINHAS?")
    for _, s in destaque.iterrows():
        idade = f", {int(s['idade'])} anos" if not pd.isna(s["idade"]) else ""
        subiu = f"  (subiu do {s['posicao_pela_nota']}º pela espera)" if s["promovida"] else ""
        print(f"\n {s['posicao']}º {s['primeiro_nome']}{idade}{subiu}")
        for motivo in listar_motivos(s):
            print(f"    • {motivo}")
    print("═" * largura)
    return lista


if __name__ == "__main__":
    cartinhas = pd.read_csv(DADOS / "novas_cartinhas.csv")
    padrinhos = pd.read_csv(DADOS / "padrinhos.csv").drop_duplicates().set_index("padrinho_id", drop=False)

    # Três perfis diferentes: com filhos detalhados, com filhos sem detalhes, sem hobbies nem filhos
    for pid in [9, 3, 1]:
        lista = mostrar(padrinhos.loc[pid].to_dict(), 150.0, cartinhas)

    # Gráfico: de onde vem a nota de cada cartinha sugerida ao último padrinho
    marca = lista["promovida"].map({True: " *", False: ""})            # * = promovida pelos dias de espera
    nomes = lista["posicao"].astype(str) + "º " + lista["primeiro_nome"] + " (" + lista["crianca_id"].astype(str) + ")" + marca
    plt.figure(figsize=(9, max(4, 0.35 * len(lista))))
    plt.barh(nomes, PESO_AFINIDADE * lista["afinidade"], color="#1F5A3E", label="Afinidade (70%)")
    plt.barh(nomes, PESO_PRIORIDADE * lista["prioridade"], left=PESO_AFINIDADE * lista["afinidade"],
             color="#A4161A", label="Prioridade (30%)")
    plt.gca().invert_yaxis()
    plt.xlabel("Nota final")
    plt.title("Como a nota de cada sugestão foi formada (* = promovida pelos dias de espera)")
    plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(GRAFICOS / "12_composicao_nota.png", dpi=120); plt.close()
    print("\nGráfico salvo em graficos/12_composicao_nota.png")
    