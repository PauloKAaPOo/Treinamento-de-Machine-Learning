# 🎁 Chance de Presente: recomendação de cartinhas de Natal

Motor de recomendação com Machine Learning do **Sistema de Apadrinhamento Solidário**, projeto em grupo da **LIA (Liga de Inteligência Artificial) do CEUMA**.

O padrinho informa seus dados (bairro, gostos, filhos e quanto quer gastar) e o sistema mostra **20 cartinhas ordenadas pela combinação com ele**, cada uma com a explicação do porquê foi sugerida. Crianças que esperam há mais tempo ganham prioridade.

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
Afinidade  = probabilidade do modelo de match (padrinho aceitar a cartinha)
Prioridade = 60% risco de não receber + 40% dias de espera (limitado a 90 dias)
```

O modelo de match usa 7 características do par padrinho × criança: gostos em comum com o padrinho, gostos em comum com os filhos, mesmo bairro, filho com idade próxima, menor diferença de idade, se informou filhos e quanto do orçamento o presente usa.

### Regra dos dias de espera

Depois da nota, uma regra garante que quem espera muito apareça bem posicionado:

| Espera | Posição garantida |
|---|---|
| até 30 dias | normal (pela nota) |
| mais de 30 dias | top 10 |
| mais de 75 dias | top 5 |
| mais de 100 dias | **1º lugar**, para receber logo |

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
| Risco: base | 0.740 | acerta só 50% das crianças que **não** receberam |
| Risco: configurado | **0.748** | acerta **68%** das que não receberam, com menos overfitting (treino 1.00 → 0.79) |
| Match: Regressão Logística | **0.748** | validação cruzada 0.742 ± 0.021; encontra 61% dos aceites |

O fator que mais pesa no match é o **uso do orçamento** (peso −1.17): quanto mais caro o presente em relação ao valor do padrinho, menor a chance de ele aceitar. Depois vêm os gostos em comum com o padrinho (+0.38) e ter um filho de idade próxima (+0.29).

### Validação com dados novos (nunca vistos no treino)

| | Resultado |
|---|---|
| Modelo de match | ROC-AUC 0.741 (estável em relação ao teste) |
| Modelo de risco | ROC-AUC 0.639 (cai em dados novos; ponto a melhorar) |
| **Sistema completo** | **52.9%** das sugestões aceitas contra **28.1%** escolhendo ao acaso: **1.9x melhor** |

### Comparação de algoritmos (`Comparacao_modelos/`)

| Tarefa | Melhor modelo | Métrica |
|---|---|---|
| Regressão (nota de compatibilidade) | XGBoost | R² ≈ 0.84 |
| Classificação (padrinho aceitou?) | Regressão Logística | ROC-AUC ≈ 0.83 |
| Padrinho ideal | — | acerta o melhor no top 1 em ~63% e no top 3 em ~94% dos pedidos |

A Regressão Logística foi escolhida para o match porque teve desempenho igual ao do Random Forest, é mais leve e **mostra o peso de cada característica**, o que permite explicar as recomendações.

---

## Observações

- Os números de **semente** (`SEMENTE = 2028`, `2029`) **não são anos**. São só o "número do sorteio" que faz os dados aleatórios saírem sempre iguais, para os resultados poderem ser reproduzidos.
- Para retreinar com dados reais, basta substituir os CSVs de `dados/` mantendo as mesmas colunas e rodar os passos de treino.
- Próximo passo planejado: expor o `recomendar()` como uma API (FastAPI) para o site do sistema.

## Tecnologias

Python 3.12 · pandas · scikit-learn · XGBoost · matplotlib · joblib
