import json
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import PGVector

# Carrega variáveis de ambiente
load_dotenv()

def load_json_files(docs_dir: str = "docs") -> list[Document]:
    """Carrega todos os arquivos JSON do diretório de docs"""
    documents = []
    docs_path = Path(docs_dir)
    
    for json_file in docs_path.glob("*.json"):
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
            # Formata o JSON em texto estruturado para melhor chunking
            text_content = format_service_data(data)
            
            doc = Document(
                page_content=text_content,
                metadata={
                    "source": str(json_file),
                    "service": data.get("service", "unknown")
                }
            )
            documents.append(doc)
    
    return documents

def format_service_data(data: dict) -> str:
    """Formata os dados do serviço em texto estruturado"""
    lines = []
    
    # Informações básicas
    lines.append(f"# {data.get('service', 'Unknown Service')}")
    lines.append(f"\n{data.get('description', '')}")
    
    # Endpoints
    if 'endpoints' in data and data['endpoints']:
        lines.append("\n## Endpoints")
        for endpoint in data['endpoints']:
            method = endpoint.get('method', '')
            path = endpoint.get('path', '')
            desc = endpoint.get('description', '')
            lines.append(f"- {method} {path}: {desc}")
    
    # Events produced
    if 'events_produced' in data and data['events_produced']:
        lines.append("\n## Events Produced (Published by this service)")
        for event in data['events_produced']:
            lines.append(f"- Este serviço PUBLICA o evento: {event}")
    
    # Events consumed
    if 'events_consumed' in data and data['events_consumed']:
        lines.append("\n## Events Consumed (Subscribed by this service)")
        for event in data['events_consumed']:
            lines.append(f"- Este serviço CONSOME o evento: {event}")
    
    # Queues
    if 'queues' in data and data['queues']:
        lines.append("\n## Queues")
        for queue in data['queues']:
            lines.append(f"- {queue}")
    
    # Database tables
    if 'database_tables' in data and data['database_tables']:
        lines.append("\n## Database Tables")
        for table in data['database_tables']:
            lines.append(f"- {table}")
    
    return "\n".join(lines)

def create_chunks(documents: list[Document]) -> list[Document]:
    """Cria chunks dos documentos"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n## ", "\n### ", "\n- ", "\n\n", "\n", " ", ""]
    )
    
    chunks = splitter.split_documents(documents)
    print(f"✅ Criados {len(chunks)} chunks de {len(documents)} documentos")
    
    return chunks

def save_to_pgvector(chunks: list[Document], collection_name: str = "services"):
    """Gera embeddings e salva no pgvector"""
    
    # Configura a connection string do PostgreSQL
    # Formato: postgresql://user:password@host:port/database
    connection_string = os.getenv(
        "PG_CONNECTION_STRING",
        "postgresql://vincillm:vincillm@localhost:5439/vincillm"
    )
    
    print(f"📊 Gerando embeddings para {len(chunks)} chunks...")
    
    # Inicializa OpenAI Embeddings
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    # Cria o vector store e salva no pgvector
    try:
        vectorstore = PGVector.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=collection_name,
            connection_string=connection_string,
            pre_delete_collection=False  # Mude para True se quiser limpar antes de inserir
        )
        
        print(f"✅ {len(chunks)} chunks salvos no pgvector (collection: {collection_name})")
        return vectorstore
        
    except Exception as e:
        print(f"❌ Erro ao salvar no pgvector: {e}")
        print("\nVerifique se:")
        print("1. PostgreSQL está rodando")
        print("2. A extensão pgvector está instalada: CREATE EXTENSION vector;")
        print("3. As credenciais no arquivo .env estão corretas")
        raise

def main():
    """Função principal"""
    print("🚀 Iniciando processamento de chunks...")
    
    # 1. Carrega documentos JSON
    print("\n📁 Carregando arquivos JSON...")
    documents = load_json_files("docs")
    print(f"✅ Carregados {len(documents)} documentos")
    
    # 2. Cria chunks
    print("\n✂️  Criando chunks...")
    chunks = create_chunks(documents)
    
    # Mostra exemplos de chunks
    print("\n📄 Exemplo de chunks:")
    for i, chunk in enumerate(chunks[:2]):
        print(f"\n--- Chunk {i+1} ---")
        print(chunk.page_content[:200] + "...")
        print(f"Metadata: {chunk.metadata}")
    
    # 3. Salva no pgvector
    print("\n💾 Salvando no pgvector...")
    vectorstore = save_to_pgvector(chunks)
    
    print("\n✅ Processamento concluído!")
    
    # Teste de busca (opcional)
    print("\n🔍 Testando busca...")
    results = vectorstore.similarity_search("pagamento", k=2)
    print(f"Encontrados {len(results)} resultados para 'pagamento':")
    for i, doc in enumerate(results):
        print(f"\nResultado {i+1}:")
        print(doc.page_content[:150] + "...")

if __name__ == "__main__":
    main()