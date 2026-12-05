"""
Passo 7 - Primeiro modelo: Random Forest SEM ajustar parâmetros.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # deixa as pastas do projeto importáveis

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

from preparar import carregar_e_dividir, montar_preprocessador
from treino.avaliar import avaliar

X_treino, X_teste, y_treino, y_teste = carregar_e_dividir()
print(f"Treino: {len(X_treino)} crianças | Teste: {len(X_teste)} crianças")

modelo_base = Pipeline([
    ("preparo", montar_preprocessador()),                     # preenche vazios e transforma textos
    ("modelo", RandomForestClassifier(random_state=42)),      # só random_state, para o resultado se repetir
])
modelo_base.fit(X_treino, y_treino)                           # o TREINO acontece aqui

avaliar("Modelo base", modelo_base, X_treino, y_treino, X_teste, y_teste, prefixo="07_base")