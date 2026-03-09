from openai import OpenAI
import subprocess
import sys

client = OpenAI()

# Texto para gerar o embedding
query_text = "Qual serviço PUBLICA o evento payment.created?"

response = client.embeddings.create(
    model="text-embedding-3-small",
    input=query_text
)

embedding = response.data[0].embedding

# Converte o embedding para formato string compatível com PostgreSQL
embedding_str = str(embedding)

# Gera a query SQL formatada
sql_query = f"""SELECT
    document,
    cmetadata,
    (embedding <=> '{embedding_str}'::vector) as distance
FROM langchain_pg_embedding
ORDER BY distance
LIMIT 5;"""

# Copia automaticamente para o clipboard (macOS)
try:
    subprocess.run(['pbcopy'], input=sql_query.encode('utf-8'), check=True)
    clipboard_status = "✅ Query copiada para o clipboard!"
except:
    clipboard_status = "⚠️  Não foi possível copiar automaticamente"

print("=" * 80)
print(f"💬 Query: {query_text}")
print("=" * 80)
print(f"\n{clipboard_status}\n")
print("📝 SQL Query:\n")
print(sql_query)
print("\n" + "=" * 80)