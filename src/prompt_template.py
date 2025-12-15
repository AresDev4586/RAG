from pathlib import Path
from typing import Optional


def load_orchestrator_prompt(template_path: Optional[str] = None) -> str:
    """
    Carga el prompt de orquestación desde el archivo markdown.
    
    Args:
        template_path: Ruta al archivo de prompt. Si es None, busca en res/adcatation_llms.md
    
    Returns:
        String con el template del prompt
    """
    if template_path is None:
        # Buscar el archivo relativo al directorio del proyecto
        script_dir = Path(__file__).parent.parent
        template_path = script_dir / "res" / "adcatation_llms.md"
    
    template_file = Path(template_path)
    
    if not template_file.exists():
        raise FileNotFoundError(
            f"Archivo de prompt no encontrado en {template_file}. "
            f"Asegúrate de que res/adcatation_llms.md existe."
        )
    
    with open(template_file, "r", encoding="utf-8") as f:
        template = f.read()
    
    return template


def format_prompt(
    chat_history: str,
    context: str,
    query: str,
    template_path: Optional[str] = None
) -> str:
    """
    Formatea el prompt de orquestación con los valores proporcionados.
    
    Args:
        chat_history: Historial de conversación formateado
        context: Contexto de documentos de ChromaDB
        query: Pregunta del usuario
        template_path: Ruta al archivo de prompt (opcional)
    
    Returns:
        String con el prompt formateado
    """
    template = load_orchestrator_prompt(template_path)
    
    # Formatear el template con los valores
    formatted = template.format(
        chat_history=chat_history if chat_history else "No hay historial de conversación previo.",
        context=context if context else "No hay contexto de documentos disponible.",
        query=query
    )
    
    return formatted


def get_chat_prompt_template(template_path: Optional[str] = None) -> str:
    """
    Obtiene el template del prompt en formato compatible con ChatPromptTemplate de LangChain.
    
    Args:
        template_path: Ruta al archivo de prompt (opcional)
    
    Returns:
        String con el template listo para usar con ChatPromptTemplate.from_template()
    """
    template = load_orchestrator_prompt(template_path)
    
    # El template ya tiene los placeholders {chat_history}, {context}, {query}
    # que son compatibles con ChatPromptTemplate
    return template

