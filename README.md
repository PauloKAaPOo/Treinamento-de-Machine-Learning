# 🎁 Chance de Presente: recomendação de cartinhas de Natal

Motor de recomendação com Machine Learning do **Sistema de Apadrinhamento Solidário**, projeto em grupo da **LIA (Liga de Inteligência Artificial) do CEUMA**.

O padrinho informa seus dados (bairro, gostos, filhos e quanto quer gastar) e o sistema mostra **20 cartinhas ordenadas pela combinação com ele**, cada uma com a explicação do porquê foi sugerida. Atende crianças de **3 a 17 anos** (`IDADE_MIN` e `IDADE_MAX` em `constantes.py`). Crianças que esperam há mais tempo ganham prioridade.

> ⚠️ Todos os dados são **sintéticos** (gerados por script). Nenhuma criança ou padrinho real está no projeto.

---

## Como funciona

O sistema usa **dois modelos** e junta os resultados em uma nota de 0 a 100:

| Modelo | Pergunta que responde | Algoritmo |
|---|---|---|
| **Risco** | "Essa criança corre risco de ficar sem presente?" | Random Forest |
| **Match** | "Esse padrinho vai querer essa cartinha?" | Regressão Logística |

```
Nota       = 70% afinidade + 30% prioridade
Afinidade  = pontuação do modelo de match (0 a 100)
Prioridade = 60% risco de não receber (modelo de risco) + 40% dias de espera (proporcional aos 30 dias da campanha)
```

- O modelo de **risco** olha só a criança: idade, valor e categoria do pedido, se escreveu carta, gostos informados e bairro. **Não usa o gênero** (não deve mudar a prioridade de ninguém) **nem os dias de espera** (a espera é tratada pela regra abaixo, de forma explícita).
- O modelo de **match** usa 7 características do par padrinho × criança: gostos em comum com o padrinho, gostos em comum com os filhos, mesmo bairro, filho com idade próxima, menor diferença de idade, se informou filhos e se o presente **cabe no orçamento** (sim/não).
- A afinidade e a prioridade são **pontuações para ordenar** as cartinhas, e não chances reais: os modelos são treinados com `class_weight="balanced"` para dar atenção aos casos raros, o que deixa os números mais altos sem mudar a ordem.

### Regra dos dias de espera

Depois da nota, uma regra garante que quem espera muito apareça bem posicionado:

| Espera | Posição garantida |
|---|---|
| até 7 dias | normal (pela nota) |
| mais de 7 dias | top 10 |
| mais de 14 dias | top 5 |
| mais de 21 dias | **1º lugar**, para receber logo |

A campanha dura **30 dias** (as cartinhas esperam de 0 a 30 dias). A duração e as faixas ficam em `constantes.py` (`ESPERA_MAXIMA` e `REGRAS_ESPERA`): mudando lá, todo o sistema acompanha.

- Só sobe quem **combina** com o padrinho (pelo menos 1 gosto em comum com ele ou com os filhos).
- Limite de promovidas: **1** no top 5, **2** no top 10 e **5** nas 20 cartinhas, para a lista continuar personalizada.
- As promovidas aparecem com ⏰ e a explicação mostra de qual posição subiram.

---

## Estrutura

```
Chance_presente/
├── consultar_padrinho.py    # cadastra um padrinho e mostra as 20 cartinhas
├── recomendar.py            # junta os 2 modelos, aplica a regra dos dias e explica
├── features_match.py        # transforma padrinho + criança nas 7 características
├── preparar.py              # limpeza e preparação dos dados das crianças
├── constantes.py            # caminhos das pastas e listas oficiais (bairros, gostos)
├── requirements.txt
│
├── treino/                  # cria os dados e treina os modelos
│   ├── gerar_dados.py
│   ├── treinar_base.py      # modelo de risco sem ajuste (para comparação)
│   ├── treinar_ajustado.py  # modelo de risco configurado
│   ├── gerar_pares.py       # histórico padrinho x criança
│   ├── treinar_match.py     # modelo de match
│   └── avaliar.py           # métricas e gráficos compartilhados
│
├── verificacoes/            # análise e validação
│   ├── explorar.py          # análise exploratória (gráficos 01 a 06)
│   └── validar_modelo.py    # testa tudo com dados novos
│
├── graficos/                # todos os gráficos gerados
├── dados/                   # (gerado) CSVs
├── modelos/                 # (gerado) modelos treinados .joblib
│
└── Comparacao_modelos/      # estudo comparando algoritmos
    ├── gerar_dataset_supervisionado.py
    ├── preparar_dados.py
    ├── regressao.py         # Linear x SVR x XGBoost
    ├── classificacao.py     # Logística x SVC x XGBoost
    ├── padrinho_ideal.py    # acerta o melhor padrinho para cada pedido?
    ├── treinar_final.py
    ├── recomendar_padrinhos.py
    └── imagens/
```

---

## Como rodar

Requisito: **Python 3.12**.

```powershell
# 1. Clonar e entrar na pasta
git clone https://github.com/PauloKAaPOo/Treinamento-de-Machine-Learning.git
cd Treinamento-de-Machine-Learning

# 2. Criar e ativar o ambiente virtual
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1        # Linux/Mac: source .venv/bin/activate

# 3. Instalar as bibliotecas
pip install -r requirements.txt

# 4. Gerar os dados, treinar os modelos e validar (rodar nesta ordem)
python treino/gerar_dados.py              # cria crianças, padrinhos e cartinhas
python verificacoes/explorar.py           # análise exploratória (gráficos 01 a 06)
python treino/treinar_base.py             # modelo de risco sem ajuste (comparação)
python treino/treinar_ajustado.py         # modelo de risco configurado
python treino/gerar_pares.py              # histórico padrinho x criança
python treino/treinar_match.py            # modelo de match
python recomendar.py                      # exemplo com 3 padrinhos
python verificacoes/validar_modelo.py     # validação com dados novos

# 5. Testar como padrinho
python consultar_padrinho.py
```

A ordem importa: cada passo usa o que o anterior gerou (os modelos precisam dos dados, e a recomendação precisa dos modelos).

### Estudo de comparação de modelos

```powershell
python Comparacao_modelos/gerar_dataset_supervisionado.py --linhas 5000
python Comparacao_modelos/regressao.py
python Comparacao_modelos/classificacao.py
python Comparacao_modelos/padrinho_ideal.py
python Comparacao_modelos/treinar_final.py
python Comparacao_modelos/recomendar_padrinhos.py
```

---

## Resultados

### Modelos do sistema (dados de teste)

| Modelo | ROC-AUC | Destaque |
|---|---|---|
| Risco: base | 0.501 | sem limites, as árvores decoram o ruído (treino 1.00) e acertam só 36% das crianças que **não** receberam |
| Risco: configurado | **0.562** | acerta **56%** das que não receberam, com menos overfitting (treino 1.00 → 0.73) |
| Match: Regressão Logística | **0.758** | validação cruzada 0.768 ± 0.012; encontra 68% dos aceites |

O fator que mais pesa no match é o presente **caber no orçamento** (peso +1.18). Depois vêm os gostos em comum com o padrinho (+0.45) e ter um filho de idade próxima (+0.37).

O modelo de risco é o ponto mais fraco: sem a espera (que agora é uma regra do sistema), ele só tem sinais fracos da própria criança. Por isso ele vale só 60% da prioridade, que por sua vez vale só 30% da nota.

### Validação com dados novos (nunca vistos no treino)

| | Resultado |
|---|---|
| Modelo de match | ROC-AUC 0.763 (estável em relação ao teste) |
| Modelo de risco | ROC-AUC 0.601 (o teste tem só 99 crianças, por isso varia mais) |
| **Sistema completo** | **52.5%** das sugestões aceitas contra **27.5%** escolhendo ao acaso: **1.9x melhor** |

> **Importante:** os dados novos são criados com a **mesma regra escondida** que gerou os dados de treino. A validação mostra que os modelos **descobriram essa regra** (e não decoraram os exemplos), mas não prova o desempenho com padrinhos e crianças reais. Para isso, os modelos precisam ser retreinados e validados com o histórico real das campanhas.

### Comparação de algoritmos (`Comparacao_modelos/`)

| Tarefa | Melhor modelo | Métrica |
|---|---|---|
| Regressão (nota de compatibilidade) | XGBoost | R² ≈ 0.84 (0.835) |
| Classificação (padrinho aceitou?) | Regressão Logística | ROC-AUC ≈ 0.83 |
| Padrinho ideal | — | acerta o melhor no top 1 em ~63% e no top 3 em ~93% dos pedidos |

A Regressão Logística foi escolhida para o match porque teve desempenho igual ao do Random Forest, é mais leve e **mostra o peso de cada característica**, o que permite explicar as recomendações.

---

## Observações

- Os números de **semente** (`SEMENTE = 2028`, `2029`) **não são anos**. São só o "número do sorteio" que faz os dados aleatórios saírem sempre iguais, para os resultados poderem ser reproduzidos.
- Para retreinar com dados reais, basta substituir os CSVs de `dados/` mantendo as mesmas colunas e rodar os passos de treino.
- Próximo passo planejado: expor o `recomendar()` como uma API (FastAPI) para o site do sistema.

## Tecnologias

Python 3.12 · pandas · scikit-learn · XGBoost · matplotlib · joblib
