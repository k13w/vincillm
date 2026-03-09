# Setup PostgreSQL com pgvector

## 1. Instalar PostgreSQL (se não tiver)

### macOS:
```bash
brew install postgresql@15
brew services start postgresql@15
```

## 2. Instalar extensão pgvector

```bash
# Instalar pgvector
brew install pgvector

# Ou usando Docker:
docker run -d \
  --name pgvector \
  -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=vincillm \
  -p 5432:5432 \
  ankane/pgvector
```

## 3. Criar banco de dados e habilitar extensão

```bash
# Conectar ao PostgreSQL
psql postgres

# Criar banco
CREATE DATABASE vincillm;

# Conectar ao banco
\c vincillm

# Habilitar extensão pgvector
CREATE EXTENSION vector;

# Verificar
\dx
```

## 4. Configurar variáveis de ambiente

```bash
# Copiar o arquivo de exemplo
cp .env.example .env

# Editar o .env com suas credenciais
# OPENAI_API_KEY=sk-...
# PG_CONNECTION_STRING=postgresql://postgres:postgres@localhost:5432/vincillm
```

## 5. Instalar dependências Python

```bash
# Ativar ambiente virtual
source .venv/bin/activate

# Instalar/atualizar dependências
pip install -e .
```

## 6. Executar o processador de chunks

```bash
python tools/chunk-processor.py
```

## O que o script faz:

1. ✅ Carrega todos os arquivos JSON do diretório `docs/`
2. ✂️ Converte em texto estruturado e cria chunks
3. 🤖 Gera embeddings usando OpenAI (text-embedding-3-small)
4. 💾 Salva no PostgreSQL com pgvector
5. 🔍 Faz uma busca de teste

## Estrutura no pgvector:

O script cria uma collection chamada `services` com:
- `page_content`: texto do chunk
- `embedding`: vetor de embeddings
- `metadata`: informações como source e service name
