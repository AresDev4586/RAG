from src.text_processor import chunks_pdfs
from src.chroma_db import save_to_chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
import os

if not os.getenv("OPENROUTER_API_KEY"):
    load_dotenv()

# Obtener API key de OpenRouter
openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise ValueError("OPENROUTER_API_KEY no está configurada en las variables de entorno")

print(f"✓ Usando OpenRouter API")

# Usar OpenAI Embeddings
# Modelos disponibles:
# - text-embedding-3-small: 1536 dimensiones, más económico
# - text-embedding-3-large: 3072 dimensiones, mejor calidad
# - text-embedding-ada-002: 1536 dimensiones, modelo anterior
openai_api_key = os.getenv("OPENAI_API_KEY")
if openai_api_key:
    embedding_model = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=openai_api_key
    )
    print(f"✓ Embeddings: OpenAI (text-embedding-3-small)")
else:
    raise ValueError("OPENAI_API_KEY necesaria para embeddings")

processed_documents = chunks_pdfs()

db = save_to_chroma(processed_documents, embedding_model)

query = "Dame un resumen del libro 'El Principito' breve"

docs = db.similarity_search_with_score(query, k=5)

context = "\n\n---".join([doc.page_content for doc, score in docs])


PROMPT_TEMPLATE = """
Eres un asistente muy exacto y conciso, y sueles dar datos curiosos sobre el libro "El Principito", pero principalmente responder preguntas del usuario.
Contexto: {context}
Pregunta: {query}
Respuesta: Respuesta detallada y concisa del contexto proporcionado. No incluyas información que no esté en el contexto.
"""

prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
prompt_value = prompt_template.invoke({"context": context, "query": query})

## IMPORT LLM MODEL - OpenRouter
# Usando Meta Llama 3.1 8B Instruct
# Características:
# - 8 mil millones de parámetros
# - Contexto: hasta 128k tokens
# - Multilingüe: inglés, alemán, francés, italiano, portugués, hindi, español, tailandés
# - Optimizado para instrucciones y conversación
# Versiones de paquetes:
# - langchain-openai: 0.2.10
# - openai: 1.56.0
gemini_model = ChatOpenAI(
    model="meta-llama/llama-3.1-8b-instruct",
    temperature=0.8,
    openai_api_key=openrouter_api_key,
    openai_api_base="https://openrouter.ai/api/v1",
    default_headers={
        "HTTP-Referer": "http://localhost:8000",
        "X-Title": "RAG Microservice"
    }
)

response = gemini_model.invoke(prompt_value)

print(response)