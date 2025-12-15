import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Any
from langchain_openai import ChatOpenAI


class ModelSelector:
    """
    Selector de modelos que elige el mejor modelo gratuito según el tipo de tarea.
    """
    
    def __init__(self, catalog_path: Optional[str] = None):
        """
        Inicializa el selector con el catálogo de modelos.
        
        Args:
            catalog_path: Ruta al archivo JSON del catálogo. Si es None, busca en llms-free/models_catalog.json
        """
        if catalog_path is None:
            # Buscar el catálogo relativo al directorio del proyecto
            script_dir = Path(__file__).parent.parent
            catalog_path = script_dir / "llms-free" / "models_catalog.json"
        
        self.catalog_path = Path(catalog_path)
        self.catalog = self.load_catalog()
    
    def load_catalog(self) -> Dict[str, Any]:
        """
        Carga el catálogo de modelos desde el archivo JSON.
        
        Returns:
            Dict con la información del catálogo
        """
        if not self.catalog_path.exists():
            raise FileNotFoundError(
                f"Catálogo de modelos no encontrado en {self.catalog_path}. "
                f"Ejecuta llms-free/pull_available_models.py primero para generarlo."
            )
        
        with open(self.catalog_path, "r", encoding="utf-8") as f:
            catalog = json.load(f)
        
        return catalog
    
    def get_available_models(self, task_type: str) -> List[Dict[str, Any]]:
        """
        Obtiene modelos disponibles para un tipo de tarea específico.
        
        Args:
            task_type: Tipo de tarea ("reasoning", "speed", "vision", "qa_short", "long_document", "embeddings")
        
        Returns:
            Lista de modelos disponibles filtrados y ordenados por relevancia
        """
        models = self.catalog.get("models", [])
        available = []
        
        for model in models:
            # Solo modelos UP y gratuitos
            if model.get("status") != "UP" or not model.get("free", False):
                continue
            
            # Filtrar según tipo de tarea
            capabilities = model.get("capabilities", {})
            
            if task_type == "reasoning":
                if capabilities.get("reasoning", False):
                    available.append(model)
                # También incluir modelos grandes que suelen tener mejor razonamiento
                elif any(x in model["id"].lower() for x in ["70b", "72b", "405b"]):
                    available.append(model)
            
            elif task_type == "speed":
                # Modelos rápidos: 8B o modelos en Groq
                if model.get("provider") == "groq":
                    available.append(model)
                elif "8b" in model["id"].lower() or "8b" in model["name"].lower():
                    available.append(model)
            
            elif task_type == "vision":
                if capabilities.get("vision", False):
                    available.append(model)
            
            elif task_type == "qa_short":
                # Modelos pequeños y rápidos para QA
                if "8b" in model["id"].lower() or "8b" in model["name"].lower():
                    available.append(model)
                elif model.get("provider") == "groq":
                    available.append(model)
            
            elif task_type == "long_document":
                # Modelos con contexto grande
                context = model.get("context_window", 0)
                if context >= 128000:
                    available.append(model)
            
            elif task_type == "embeddings":
                if capabilities.get("embeddings", False):
                    available.append(model)
            
            else:
                # Para otros tipos, incluir todos los modelos disponibles
                available.append(model)
        
        # Ordenar por relevancia (priorizar modelos con capacidades específicas)
        if task_type == "reasoning":
            available.sort(key=lambda x: (
                not x.get("capabilities", {}).get("reasoning", False),
                -x.get("context_window", 0)
            ))
        elif task_type == "speed":
            available.sort(key=lambda x: (
                x.get("provider") != "groq",
                "8b" not in x["id"].lower() and "8b" not in x["name"].lower()
            ))
        elif task_type == "long_document":
            available.sort(key=lambda x: -x.get("context_window", 0))
        
        return available
    
    def select_model(self, task_type: str, preferred_provider: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """
        Selecciona el mejor modelo para un tipo de tarea.
        
        Args:
            task_type: Tipo de tarea
            preferred_provider: Proveedor preferido (opcional)
        
        Returns:
            Dict con información del modelo seleccionado, o None si no hay modelos disponibles
        """
        available = self.get_available_models(task_type)
        
        if not available:
            return None
        
        # Si hay un proveedor preferido, priorizarlo
        if preferred_provider:
            preferred = [m for m in available if m.get("provider") == preferred_provider]
            if preferred:
                return preferred[0]
        
        # Retornar el primer modelo (ya está ordenado por relevancia)
        return available[0]
    
    def get_model_provider_config(self, model: Dict[str, Any]) -> Dict[str, Any]:
        """
        Obtiene la configuración de API según el proveedor del modelo.
        
        Args:
            model: Dict con información del modelo
        
        Returns:
            Dict con configuración para ChatOpenAI o el cliente apropiado
        """
        provider = model.get("provider", "openrouter")
        model_id = model.get("id", "")
        
        config = {
            "model": model_id,
            "temperature": 0.8,
        }
        
        if provider == "openrouter":
            openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
            if not openrouter_api_key:
                raise ValueError("OPENROUTER_API_KEY no está configurada")
            
            config.update({
                "openai_api_key": openrouter_api_key,
                "openai_api_base": "https://openrouter.ai/api/v1",
                "default_headers": {
                    "HTTP-Referer": "http://localhost:8000",
                    "X-Title": "RAG Microservice"
                }
            })
        
        elif provider == "groq":
            groq_api_key = os.getenv("GROQ_API_KEY")
            if not groq_api_key:
                raise ValueError("GROQ_API_KEY no está configurada")
            
            config.update({
                "openai_api_key": groq_api_key,
                "openai_api_base": "https://api.groq.com/openai/v1"
            })
        
        elif provider == "google":
            google_api_key = os.getenv("GOOGLE_API_KEY")
            if not google_api_key:
                raise ValueError("GOOGLE_API_KEY no está configurada")
            
            # Para Google, necesitaríamos usar langchain_google_genai
            # Por ahora, usamos OpenRouter como fallback si está disponible
            openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
            if openrouter_api_key:
                config.update({
                    "openai_api_key": openrouter_api_key,
                    "openai_api_base": "https://openrouter.ai/api/v1",
                    "default_headers": {
                        "HTTP-Referer": "http://localhost:8000",
                        "X-Title": "RAG Microservice"
                    }
                })
            else:
                raise ValueError("GOOGLE_API_KEY no está configurada y OPENROUTER_API_KEY tampoco")
        
        elif provider == "cloudflare":
            # Cloudflare requiere configuración especial
            # Por ahora, usar OpenRouter como fallback
            openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
            if openrouter_api_key:
                config.update({
                    "openai_api_key": openrouter_api_key,
                    "openai_api_base": "https://openrouter.ai/api/v1",
                    "default_headers": {
                        "HTTP-Referer": "http://localhost:8000",
                        "X-Title": "RAG Microservice"
                    }
                })
            else:
                raise ValueError("Cloudflare requiere configuración especial. OPENROUTER_API_KEY no está disponible como fallback")
        
        else:
            # Default: usar OpenRouter
            openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
            if not openrouter_api_key:
                raise ValueError(f"Proveedor {provider} no soportado directamente y OPENROUTER_API_KEY no está configurada")
            
            config.update({
                "openai_api_key": openrouter_api_key,
                "openai_api_base": "https://openrouter.ai/api/v1",
                "default_headers": {
                    "HTTP-Referer": "http://localhost:8000",
                    "X-Title": "RAG Microservice"
                }
            })
        
        return config
    
    def create_llm_instance(self, model: Dict[str, Any]) -> ChatOpenAI:
        """
        Crea una instancia de ChatOpenAI configurada para el modelo seleccionado.
        
        Args:
            model: Dict con información del modelo
        
        Returns:
            Instancia de ChatOpenAI configurada
        """
        config = self.get_model_provider_config(model)
        return ChatOpenAI(**config)
    
    def validate_model_status(self, model_id: str) -> bool:
        """
        Valida si un modelo está disponible.
        
        Args:
            model_id: ID del modelo a validar
        
        Returns:
            True si el modelo está disponible, False en caso contrario
        """
        models = self.catalog.get("models", [])
        for model in models:
            if model.get("id") == model_id:
                return model.get("status") == "UP" and model.get("free", False)
        return False
    
    def get_fallback_model(self, task_type: str) -> Optional[Dict[str, Any]]:
        """
        Obtiene un modelo de fallback si el modelo principal falla.
        
        Args:
            task_type: Tipo de tarea
        
        Returns:
            Dict con información del modelo de fallback
        """
        # Intentar con un modelo más genérico
        if task_type == "reasoning":
            # Fallback a modelos grandes
            return self.select_model("long_document")
        elif task_type == "speed":
            # Fallback a cualquier modelo 8B
            return self.select_model("qa_short")
        else:
            # Fallback a cualquier modelo disponible
            available = self.get_available_models("qa_short")
            if available:
                return available[0]
            return None

