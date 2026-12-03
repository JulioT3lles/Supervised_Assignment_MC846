# Supervised Assignment

## Como reproduzir o ambiente e os experimentos

```bash
# 1. Sincronizar o ambiente com o lockfile determinístico
uv sync

# 2. Executar o pipeline completo (treino + avaliação + interpretabilidade)
uv run python src/main.py

# Ou pular o retreino usando os artefatos persistidos em outputs/models/
uv run python src/main.py --skip-train

# 3. (Opcional) Abrir o notebook de validação do Gate de Sanidade
uv run --with jupyter jupyter lab
```