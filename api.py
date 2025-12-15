from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
import os
from src.text_processor import chunks_pdfs
from src.chroma_db import load_chroma, save_to_chroma
from src.conversation_memory import MemoryManager
from src.model_selector import ModelSelector
from src.task_classifier import TaskClassifier
from src.prompt_template import get_chat_prompt_template
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate

if not os.getenv("OPENROUTER_API_KEY"):
    load_dotenv()

app = FastAPI(
    title="RAG Microservice",
    description="""
    Microservicio RAG (Retrieval-Augmented Generation) con Orquestador de Modelos.
    
    ## Características
    
    * **Procesar documentos**: Carga y procesa PDFs desde la carpeta `docs`
    * **Orquestador inteligente**: Selecciona automáticamente el mejor modelo gratuito según el tipo de tarea
    * **Consultas inteligentes**: Realiza búsquedas semánticas y genera respuestas optimizadas
    * **Base de datos vectorial**: Utiliza ChromaDB para almacenar embeddings
    * **Memoria de conversación**: Mantiene contexto de conversaciones previas por sesión
    * **Múltiples proveedores**: Soporta Groq, OpenRouter, Google, Mistral, Cohere, Cloudflare y más
    
    ## Flujo de trabajo
    
    1. Primero procesa los documentos con `/documents/process`
    2. Luego realiza consultas con `/query` (puedes usar `session_id` para mantener contexto)
    3. El sistema selecciona automáticamente el modelo más apropiado según la tarea
    """,
    version="1.0.0",
    contact={
        "name": "API Support",
    },
    license_info={
        "name": "MIT",
    },
)

# CORS para permitir llamadas desde NestJS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción, especifica el dominio de NestJS
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modelos globales (se inicializan al arrancar)
embedding_model = None
db = None
gemini_model = None
memory_manager = None
model_selector = None
task_classifier = None

# Inicializar modelos al arrancar
@app.on_event("startup")
async def startup_event():
    global embedding_model, db, gemini_model, memory_manager, model_selector, task_classifier
    
    # Obtener API key de OpenRouter
    openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
    if not openrouter_api_key:
        raise ValueError("OPENROUTER_API_KEY no está configurada en las variables de entorno")
    
    print(f"✓ Usando OpenRouter API")
    print(f"  API Key configurada: {openrouter_api_key[:10]}...{openrouter_api_key[-4:] if len(openrouter_api_key) > 14 else '***'}")
    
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
        print(f"  Embeddings: OpenAI (text-embedding-3-small)")
    else:
        print(f"⚠ Advertencia: OPENAI_API_KEY no configurada, embeddings pueden fallar")
        embedding_model = None
    
    # Cargar ChromaDB existente o crear nueva si no existe
    if embedding_model:
        try:
            db = load_chroma(embedding_model)
            print("ChromaDB cargada exitosamente")
        except FileNotFoundError:
            print("ChromaDB no existe, se creará al procesar documentos")
            db = None
        except Exception as e:
            print(f"Error cargando ChromaDB: {str(e)}")
            db = None
    else:
        db = None
        print("⚠ ChromaDB no se puede cargar sin embeddings")
    
    # Inicializar modelo con OpenRouter
    # Usando Meta Llama 3.1 8B Instruct - modelo de OpenRouter
    # Características:
    # - 8 mil millones de parámetros
    # - Contexto: hasta 128k tokens
    # - Multilingüe: inglés, alemán, francés, italiano, portugués, hindi, español, tailandés
    # - Optimizado para instrucciones y conversación
    # - Licencia: Llama 3.1 Community License (uso comercial permitido)
    # Versiones de paquetes requeridas:
    # - langchain-openai: 0.2.10 (instalado)
    # - openai: 1.56.0 (instalado)
    gemini_model = ChatOpenAI(
        model="meta-llama/llama-3.1-8b-instruct",
        temperature=0.8,
        openai_api_key=openrouter_api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        default_headers={
            "HTTP-Referer": "http://localhost:8000",  # Opcional: para tracking
            "X-Title": "RAG Microservice"  # Opcional: nombre de la app
        }
    )
    # Verificar configuración del modelo
    print(f"[DEBUG STARTUP] Tipo de modelo: {type(gemini_model).__name__}")
    print(f"[DEBUG STARTUP] API Base configurada: {getattr(gemini_model, 'openai_api_base', 'NO ENCONTRADA')}")
    print(f"[DEBUG STARTUP] Modelo configurado: {getattr(gemini_model, 'model_name', 'NO ENCONTRADO')}")
    print(f"[DEBUG STARTUP] API Key presente: {bool(getattr(gemini_model, 'openai_api_key', None))}")
    print(f"✓ Modelo inicializado con OpenRouter")
    print(f"  Modelo: meta-llama/llama-3.1-8b-instruct (Meta Llama 3.1 8B Instruct)")
    print(f"  Características: 8B parámetros, 128k tokens contexto, multilingüe")
    print(f"  Endpoint: https://openrouter.ai/api/v1")
    print(f"  Autenticación: OpenRouter API Key")
    print(f"  Paquetes: langchain-openai 0.2.10, openai 1.56.0")
    
    # Inicializar gestor de memoria
    memory_manager = MemoryManager(window_size=5)
    print("MemoryManager inicializado")
    
    # Inicializar orquestador de modelos
    try:
        model_selector = ModelSelector()
        print(f"✓ ModelSelector inicializado - {model_selector.catalog.get('total_models', 0)} modelos disponibles")
    except FileNotFoundError as e:
        print(f"⚠ Advertencia: {str(e)}")
        print("  El orquestador usará modelo por defecto hasta que se genere el catálogo")
        model_selector = None
    
    task_classifier = TaskClassifier()
    print("✓ TaskClassifier inicializado")

# Modelos Pydantic para requests/responses
class QueryRequest(BaseModel):
    """Modelo para solicitudes de consulta"""
    query: str = Field(
        ...,
        description="La pregunta o consulta a realizar sobre los documentos",
        example="¿Cuál es el tema principal del libro El Principito?"
    )
    k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Número de documentos similares a recuperar (mínimo 1, máximo 20)",
        example=5
    )
    session_id: str = Field(
        default="default",
        description="Identificador único de la sesión de conversación. Si no se proporciona, se usa 'default'",
        example="user-123"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "query": "¿Cuál es el tema principal del libro El Principito?",
                "k": 5,
                "session_id": "user-123"
            }
        }

class QueryResponse(BaseModel):
    """Modelo para respuestas de consulta"""
    answer: str = Field(
        ...,
        description="La respuesta generada por el modelo basada en el contexto",
        example="El tema principal del libro El Principito es..."
    )
    sources: list[dict] = Field(
        ...,
        description="Lista de documentos fuente utilizados para generar la respuesta",
        example=[
            {
                "content": "Fragmento del documento...",
                "score": 0.85,
                "source": "docs/el_principito.pdf"
            }
        ]
    )

class ProcessDocumentsResponse(BaseModel):
    """Modelo para respuestas de procesamiento de documentos"""
    message: str = Field(
        ...,
        description="Mensaje de confirmación del procesamiento",
        example="Documentos procesados exitosamente"
    )
    chunks_processed: int = Field(
        ...,
        description="Número de chunks procesados y almacenados",
        example=150
    )

# Endpoints
@app.get(
    "/health",
    tags=["Health"],
    summary="Verificar estado del servicio",
    description="Endpoint para verificar que el servicio está funcionando correctamente",
    response_description="Estado del servicio y base de datos"
)
async def health():
    """
    Verifica el estado del servicio y si la base de datos está cargada.
    
    - **status**: Estado del servicio (siempre "ok" si el endpoint responde)
    - **db_loaded**: Indica si la base de datos ChromaDB está cargada
    """
    return {"status": "ok", "db_loaded": db is not None}

@app.post(
    "/query",
    response_model=QueryResponse,
    tags=["Consultas"],
    summary="Realizar una consulta sobre los documentos",
    description="""
    Realiza una consulta semántica sobre los documentos procesados.
    
    Este endpoint:
    1. Clasifica el tipo de tarea (razonamiento, velocidad, visión, QA, documentos largos)
    2. Selecciona automáticamente el mejor modelo gratuito disponible
    3. Busca los documentos más similares a la consulta
    4. Construye un contexto con los documentos encontrados
    5. Genera una respuesta usando el modelo seleccionado
    
    **Nota**: La base de datos debe estar inicializada procesando documentos primero.
    """,
    response_description="Respuesta generada con las fuentes utilizadas"
)
async def query(request: QueryRequest):
    """
    Realiza una consulta sobre los documentos procesados.
    
    - **query**: La pregunta a realizar
    - **k**: Número de documentos similares a recuperar (opcional, por defecto 5)
    - **session_id**: Identificador de sesión para mantener contexto de conversación (opcional, por defecto "default")
    
    Retorna una respuesta generada por el modelo y las fuentes utilizadas.
    """
    if db is None:
        raise HTTPException(status_code=503, detail="Base de datos no inicializada. Procesa documentos primero.")
    
    if memory_manager is None:
        raise HTTPException(status_code=503, detail="MemoryManager no inicializado.")
    
    try:
        # Obtener historial de conversación previo
        chat_history = memory_manager.get_history(request.session_id)
        
        # Debug: verificar que el historial se está cargando
        print(f"[DEBUG] Sesión: {request.session_id}, Historial presente: {bool(chat_history)}")
        if chat_history:
            print(f"[DEBUG] Historial (primeros 300 chars): {chat_history[:300]}")
        
        # Búsqueda de similitud
        docs = db.similarity_search_with_score(request.query, k=request.k)
        
        # Construir contexto
        context = "\n\n---".join([doc.page_content for doc, score in docs])
        
        # Clasificar tipo de tarea y seleccionar modelo
        selected_model = None
        llm_model = gemini_model  # Modelo por defecto
        
        if model_selector and task_classifier:
            try:
                # Clasificar tipo de tarea
                task_type = task_classifier.classify_task_type(
                    query=request.query,
                    context=context,
                    memory=chat_history
                )
                print(f"[ORCHESTRATOR] Tipo de tarea detectado: {task_type}")
                
                # Seleccionar modelo apropiado
                selected_model = model_selector.select_model(task_type)
                
                if selected_model:
                    print(f"[ORCHESTRATOR] Modelo seleccionado: {selected_model['name']} ({selected_model['provider']})")
                    # Crear instancia de LLM con el modelo seleccionado
                    llm_model = model_selector.create_llm_instance(selected_model)
                else:
                    print(f"[ORCHESTRATOR] No se encontró modelo para {task_type}, usando modelo por defecto")
            except Exception as e:
                print(f"[ORCHESTRATOR] Error en selección de modelo: {str(e)}, usando modelo por defecto")
                import traceback
                traceback.print_exc()
        
        # Usar prompt de orquestación
        try:
            prompt_template_str = get_chat_prompt_template()
            prompt_template = ChatPromptTemplate.from_template(prompt_template_str)
        except Exception as e:
            print(f"[ORCHESTRATOR] Error cargando prompt de orquestación: {str(e)}, usando prompt por defecto")
            # Fallback a prompt por defecto
            PROMPT_TEMPLATE = """
            Eres un asistente muy útil.
            
            IMPORTANTE - Historial de conversación previa:
            {chat_history}
            
            Contexto de documentos: {context}
            Pregunta: {query}
            
            Instrucciones CRÍTICAS:
            1. PRIMERO revisa el historial de conversación previa. Si la pregunta del usuario hace referencia a algo mencionado en conversaciones anteriores, DEBES usar esa información del historial.
            2. Si en el historial se mencionó algo específico (como nombres, preferencias, instrucciones, o cambios solicitados por el usuario), esa información tiene PRIORIDAD sobre el contexto de documentos.
            3. Si la pregunta pregunta sobre algo que se mencionó en el historial (por ejemplo: "¿cuál es el nombre que le puse?" o "¿qué te pedí antes?"), responde usando SOLO el historial, no busques en el contexto de documentos.
            4. Solo usa el contexto de documentos para información que NO esté en el historial.
            5. Responde de forma clara y directa, mencionando explícitamente la información del historial cuando sea relevante.
            """
            prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
        
        # Formatear chat_history (vacío si no hay historial)
        history_text = chat_history if chat_history else "No hay historial de conversación previo."
        
        # Usar invoke() en lugar de format() para obtener ChatPromptValue correctamente
        prompt_value = prompt_template.invoke(
            {
                "chat_history": history_text,
                "context": context,
                "query": request.query
            }
        )
        
        # Debug: verificar que el modelo está configurado correctamente
        print(f"[DEBUG QUERY] Modelo configurado: {type(llm_model).__name__}")
        print(f"[DEBUG QUERY] API Base: {getattr(llm_model, 'openai_api_base', 'NO ENCONTRADA')}")
        print(f"[DEBUG QUERY] Modelo: {getattr(llm_model, 'model_name', getattr(llm_model, 'model', 'NO ENCONTRADO'))}")
        print(f"[DEBUG QUERY] API Key presente: {bool(getattr(llm_model, 'openai_api_key', None))}")
        print(f"[DEBUG QUERY] Intentando invocar modelo...")
        
        # Generar respuesta - ChatOpenAI puede recibir ChatPromptValue directamente
        try:
            response = llm_model.invoke(prompt_value)
            print(f"[DEBUG QUERY] Respuesta recibida exitosamente")
        except Exception as invoke_error:
            print(f"[DEBUG QUERY] Error al invocar modelo: {type(invoke_error).__name__}: {str(invoke_error)}")
            # Intentar con modelo de fallback si hay selector y clasificador disponibles
            if selected_model and model_selector and task_classifier:
                try:
                    task_type = task_classifier.classify_task_type(request.query, context, chat_history)
                    fallback_model = model_selector.get_fallback_model(task_type)
                    if fallback_model:
                        print(f"[ORCHESTRATOR] Intentando modelo de fallback: {fallback_model['name']}")
                        llm_model = model_selector.create_llm_instance(fallback_model)
                        response = llm_model.invoke(prompt_value)
                        print(f"[ORCHESTRATOR] Respuesta generada con modelo de fallback")
                    else:
                        # Si no hay fallback, usar modelo por defecto
                        print(f"[ORCHESTRATOR] No hay modelo de fallback disponible, usando modelo por defecto")
                        response = gemini_model.invoke(prompt_value)
                except Exception as fallback_error:
                    # Si fallback también falla, usar modelo por defecto
                    print(f"[ORCHESTRATOR] Fallback falló: {str(fallback_error)}, usando modelo por defecto")
                    response = gemini_model.invoke(prompt_value)
            else:
                # Si no hay selector, usar modelo por defecto
                print(f"[ORCHESTRATOR] Usando modelo por defecto (no hay orquestador disponible)")
                response = gemini_model.invoke(prompt_value)
        
        answer = response.content if hasattr(response, 'content') else str(response)
        
        # Guardar interacción en memoria
        memory_manager.save_context(
            session_id=request.session_id,
            user_input=request.query,
            ai_output=answer
        )
        
        # Debug: verificar que se guardó correctamente
        saved_history = memory_manager.get_history(request.session_id)
        print(f"[DEBUG] Después de guardar - Historial presente: {bool(saved_history)}")
        if saved_history:
            print(f"[DEBUG] Historial guardado (primeros 200 chars): {saved_history[:200]}")
        
        # Extraer fuentes
        sources = [
            {
                "content": doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content,
                "score": float(score),
                "source": doc.metadata.get("source", "unknown")
            }
            for doc, score in docs
        ]
        
        return QueryResponse(
            answer=answer,
            sources=sources
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error procesando query: {str(e)}")

@app.post(
    "/documents/process",
    response_model=ProcessDocumentsResponse,
    tags=["Documentos"],
    summary="Procesar documentos PDF",
    description="""
    Procesa todos los documentos PDF encontrados en la carpeta `docs`.
    
    Este endpoint:
    1. Busca archivos PDF en la carpeta `docs`
    2. Divide los documentos en chunks
    3. Genera embeddings y los almacena en ChromaDB
    
    **Nota**: Este proceso puede tardar varios minutos dependiendo del número y tamaño de los PDFs.
    """,
    response_description="Confirmación del procesamiento con número de chunks procesados"
)
async def process_documents():
    """
    Procesa todos los documentos PDF de la carpeta `docs` y los almacena en ChromaDB.
    
    Retorna un mensaje de confirmación y el número de chunks procesados.
    """
    global db
    
    try:
        processed_documents = chunks_pdfs()
        
        if not processed_documents:
            raise HTTPException(status_code=400, detail="No se encontraron PDFs en la carpeta docs")
        
        db = save_to_chroma(processed_documents, embedding_model)
        
        return ProcessDocumentsResponse(
            message="Documentos procesados exitosamente",
            chunks_processed=len(processed_documents)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error procesando documentos: {str(e)}")

@app.delete(
    "/sessions/{session_id}",
    tags=["Sesiones"],
    summary="Limpiar memoria de una sesión",
    description="""
    Elimina el historial de conversación de una sesión específica.
    
    Útil para reiniciar una conversación o liberar memoria.
    
    **Nota**: La sesión se recreará automáticamente en la próxima consulta.
    """,
    response_description="Confirmación de limpieza de sesión"
)
async def clear_session(session_id: str):
    """
    Limpia la memoria de conversación de una sesión específica.
    
    - **session_id**: Identificador de la sesión a limpiar
    
    Retorna un mensaje de confirmación.
    """
    if memory_manager is None:
        raise HTTPException(status_code=503, detail="MemoryManager no inicializado.")
    
    try:
        cleared = memory_manager.clear_memory(session_id)
        if cleared:
            return {"message": f"Sesión '{session_id}' limpiada exitosamente", "session_id": session_id}
        else:
            return {"message": f"Sesión '{session_id}' no existe o ya estaba vacía", "session_id": session_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error limpiando sesión: {str(e)}")

