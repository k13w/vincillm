import os
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import PGVector

# Carrega variáveis de ambiente
load_dotenv()

def query_vectorstore(question: str, k: int = 3, score_threshold: float = None):
    """Faz uma busca no vectorstore usando a pergunta
    
    Args:
        question: Pergunta a ser buscada
        k: Número máximo de resultados
        score_threshold: Se definido, retorna apenas resultados com score menor que este valor
    """
    
    # Configura a connection string
    connection_string = os.getenv(
        "PG_CONNECTION_STRING",
        "postgresql://vincillm:vincillm@localhost:5439/vincillm"
    )
    
    # Inicializa OpenAI Embeddings
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=os.getenv("OPENAI_API_KEY")
    )
    
    # Conecta ao vectorstore existente
    vectorstore = PGVector(
        collection_name="services",
        connection_string=connection_string,
        embedding_function=embeddings
    )
    
    print(f"🔍 Buscando: '{question}'\n")
    
    # Faz a busca por similaridade
    results = vectorstore.similarity_search_with_score(question, k=k)
    
    # Filtra por score se threshold foi definido
    if score_threshold is not None:
        results = [(doc, score) for doc, score in results if score < score_threshold]
    
    print(f"📊 Encontrados {len(results)} resultados:\n")
    
    for i, (doc, score) in enumerate(results, 1):
        print(f"--- Resultado {i} (score: {score:.4f}) ---")
        print(f"Fonte: {doc.metadata.get('source', 'unknown')}")
        print(f"Serviço: {doc.metadata.get('service', 'unknown')}")
        print(f"\nConteúdo:\n{doc.page_content}\n")
    
    return results

if __name__ == "__main__":
    # Pergunta mais específica com palavras-chave que aparecem no formato dos chunks
    question = "Qual serviço PUBLICA o evento notification.sent?"
    
    # Retorna apenas resultados altamente relevantes (score < 0.4)
    # Isso filtra serviços que apenas CONSOMEM o evento
    query_vectorstore(question, k=10, score_threshold=0.4)
