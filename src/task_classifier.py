from typing import Optional
import re


class TaskClassifier:
    """
    Clasificador de tareas que determina el tipo de tarea basándose en la consulta.
    """
    
    def __init__(self):
        """Inicializa el clasificador de tareas."""
        # Patrones para detectar tipos de tareas
        self.reasoning_keywords = [
            "razonar", "razonamiento", "analizar", "análisis", "explicar por qué",
            "por qué", "cómo funciona", "causa", "efecto", "deducir", "inferir",
            "lógica", "pensar", "reflexionar", "conclusión", "demostrar", "probar"
        ]
        
        self.vision_keywords = [
            "imagen", "foto", "imágenes", "visual", "ver", "mostrar", "dibujo",
            "gráfico", "diagrama", "esquema", "imagenes", "fotografía"
        ]
        
        self.qa_short_keywords = [
            "qué es", "quién es", "cuándo", "dónde", "cuál", "cuáles",
            "definición", "significado", "breve", "resumen corto"
        ]
        
        self.long_document_keywords = [
            "resumen", "resumir", "todo el documento", "documento completo",
            "análisis completo", "extracto", "extraer información", "procesar documento"
        ]
    
    def classify_task_type(
        self, 
        query: str, 
        context: Optional[str] = None, 
        memory: Optional[str] = None
    ) -> str:
        """
        Clasifica el tipo de tarea basándose en la consulta, contexto y memoria.
        
        Args:
            query: Consulta del usuario
            context: Contexto de documentos (opcional)
            memory: Historial de conversación (opcional)
        
        Returns:
            Tipo de tarea: "reasoning", "speed", "vision", "qa_short", "long_document", "embeddings"
        """
        query_lower = query.lower()
        
        # Detectar si es una tarea de visión
        if any(keyword in query_lower for keyword in self.vision_keywords):
            return "vision"
        
        # Detectar si es una tarea de razonamiento
        if any(keyword in query_lower for keyword in self.reasoning_keywords):
            return "reasoning"
        
        # Detectar si requiere procesar documentos largos
        if context:
            context_length = len(context.split())
            if context_length > 10000:  # Más de 10k palabras
                return "long_document"
        
        # Detectar si es una consulta corta de QA
        if any(keyword in query_lower for keyword in self.qa_short_keywords):
            # Si la consulta es muy corta, es probablemente QA corto
            if len(query.split()) < 10:
                return "qa_short"
        
        # Detectar si la consulta hace referencia al historial
        if memory and len(memory) > 0:
            # Si la pregunta se refiere a algo del historial, usar velocidad
            reference_keywords = ["antes", "anterior", "mencionaste", "dijiste", "ya", "previamente"]
            if any(keyword in query_lower for keyword in reference_keywords):
                return "speed"
        
        # Detectar consultas largas que requieren razonamiento
        if len(query.split()) > 50:
            # Consultas largas suelen requerir más razonamiento
            return "reasoning"
        
        # Por defecto, usar velocidad para consultas normales
        return "speed"
    
    def is_reasoning_task(self, query: str) -> bool:
        """
        Determina si una consulta requiere razonamiento.
        
        Args:
            query: Consulta del usuario
        
        Returns:
            True si requiere razonamiento, False en caso contrario
        """
        return self.classify_task_type(query) == "reasoning"
    
    def is_vision_task(self, query: str) -> bool:
        """
        Determina si una consulta requiere visión.
        
        Args:
            query: Consulta del usuario
        
        Returns:
            True si requiere visión, False en caso contrario
        """
        return self.classify_task_type(query) == "vision"
    
    def is_long_document_task(self, query: str, context: Optional[str] = None) -> bool:
        """
        Determina si una consulta requiere procesar documentos largos.
        
        Args:
            query: Consulta del usuario
            context: Contexto de documentos (opcional)
        
        Returns:
            True si requiere procesar documentos largos, False en caso contrario
        """
        if context:
            context_length = len(context.split())
            if context_length > 10000:
                return True
        
        query_lower = query.lower()
        if any(keyword in query_lower for keyword in self.long_document_keywords):
            return True
        
        return False

