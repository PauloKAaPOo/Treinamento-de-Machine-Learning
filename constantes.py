"""
Configurações do sistema, num lugar só:
  - ONDE ficam os dados, os gráficos e os modelos;
  - as LISTAS oficiais: interesses, bairros atendidos, hobbies, presentes e nomes.

Os caminhos são calculados a partir deste arquivo, então os scripts funcionam
de qualquer pasta (terminal ou botão "Run" do VS Code).
"""
from pathlib import Path

# ---------- Pastas ----------
RAIZ = Path(__file__).resolve().parent              # a pasta Chance_presente
DADOS = RAIZ / "dados"
GRAFICOS = RAIZ / "graficos"
MODELOS = RAIZ / "modelos"
MODELO_RISCO = MODELOS / "modelo_chance_presente.joblib"
MODELO_MATCH = MODELOS / "modelo_match.joblib"
for pasta in (DADOS, GRAFICOS, MODELOS):
    pasta.mkdir(exist_ok=True)

# ---------- Campanha: tempo de espera (mude aqui, e TODO o sistema acompanha) ----------
ESPERA_MAXIMA = 30            # duração da campanha: as cartinhas esperam de 0 a 30 dias
REGRAS_ESPERA = [             # (mais de X dias, garante até a posição Y), da faixa mais forte para a mais fraca
    (21, 1),                  # mais de 21 dias -> 1º lugar, para receber logo
    (14, 5),                  # mais de 14 dias -> top 5
    (7, 10),                  # mais de  7 dias -> top 10
]

# ---------- Idade das crianças atendidas (mude aqui, e TODO o sistema acompanha) ----------
IDADE_MIN = 3                 # idade mínima da criança
IDADE_MAX = 17                # idade máxima da criança (inclusive)

# ---------- Listas oficiais ----------
INTERESSES = ["brinquedo", "esporte", "leitura", "arte", "eletronico", "ar_livre", "musica"]
BAIRROS = ["Centro", "Renascença", "Cohama", "Turu", "Angelim", "Cohab", "Calhau", "São Francisco"]
HOBBIES = ["futebol", "leitura", "música", "cozinhar", "viajar", "games", "artesanato", "corrida", "cinema"]
PRESENTES = {
    "brinquedo": [("Carrinho de controle", 120), ("Boneca", 80), ("Lego", 150), ("Quebra-cabeça", 45)],
    "esporte": [("Bola de futebol", 70), ("Patins", 180), ("Bicicleta", 450), ("Chuteira", 130)],
    "leitura": [("Kit de livros", 90), ("Gibis", 40), ("Livro de histórias", 50)],
    "arte": [("Kit de pintura", 60), ("Massinha de modelar", 30), ("Lápis de cor", 35)],
    "eletronico": [("Fone de ouvido", 90), ("Videogame portátil", 300), ("Relógio digital", 70)],
    "ar_livre": [("Pipa", 25), ("Barraca infantil", 160), ("Kit de praia", 55)],
    "musica": [("Teclado infantil", 140), ("Violão infantil", 200), ("Microfone", 50)],
}
NOMES = ["Ana", "Lucas", "Maria", "João", "Júlia", "Pedro", "Lara", "Davi", "Sofia", "Miguel",
         "Alice", "Arthur", "Helena", "Gael", "Laura", "Heitor", "Valentina", "Theo", "Cecília", "Bento"]
