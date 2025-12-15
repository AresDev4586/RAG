from typing import Dict
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage


class MemoryManager:
    """
    Gestor de memoria para múltiples sesiones de conversación.
    Mantiene un diccionario de memorias por session_id usando InMemoryChatMessageHistory.
    Implementa una ventana de memoria que mantiene solo las últimas N interacciones.
    """
    
    def __init__(self, window_size: int = 5):
        """
        Inicializa el gestor de memoria.
        
        Args:
            window_size: Número de interacciones (pares pregunta-respuesta) a mantener en la ventana de memoria (default: 5)
        """
        self.memories: Dict[str, InMemoryChatMessageHistory] = {}
        self.window_size = window_size
    
    def get_memory(self, session_id: str) -> InMemoryChatMessageHistory:
        """
        Obtiene la memoria para una sesión específica, creándola si no existe.
        
        Args:
            session_id: Identificador único de la sesión
            
        Returns:
            InMemoryChatMessageHistory: Memoria de la sesión
        """
        if session_id not in self.memories:
            self.memories[session_id] = InMemoryChatMessageHistory()
        return self.memories[session_id]
    
    def clear_memory(self, session_id: str) -> bool:
        """
        Limpia la memoria de una sesión específica.
        
        Args:
            session_id: Identificador único de la sesión
            
        Returns:
            bool: True si la sesión existía y fue limpiada, False si no existía
        """
        if session_id in self.memories:
            self.memories[session_id].clear()
            return True
        return False
    
    def _apply_window(self, messages: list[BaseMessage]) -> list[BaseMessage]:
        """
        Aplica la ventana de memoria, manteniendo solo las últimas N interacciones.
        Cada interacción consta de un HumanMessage y un AIMessage.
        
        Args:
            messages: Lista completa de mensajes
            
        Returns:
            Lista de mensajes limitada por la ventana
        """
        if self.window_size <= 0:
            return messages
        
        # Cada interacción son 2 mensajes (Human + AI)
        # Mantener las últimas window_size * 2 mensajes
        max_messages = self.window_size * 2
        if len(messages) <= max_messages:
            return messages
        
        return messages[-max_messages:]
    
    def get_history(self, session_id: str) -> str:
        """
        Obtiene el historial de conversación formateado para una sesión.
        Aplica la ventana de memoria para mantener solo las últimas N interacciones.
        
        Args:
            session_id: Identificador único de la sesión
            
        Returns:
            str: Historial formateado como string
        """
        memory = self.get_memory(session_id)
        messages = memory.messages
        
        if not messages:
            return ""
        
        # Aplicar ventana de memoria
        messages = self._apply_window(messages)
        
        # Formatear mensajes como string de forma más clara y estructurada
        history_text = ""
        interaction_num = 1
        for i, message in enumerate(messages):
            print(f"Interacción {interaction_num} - {i}")
            if isinstance(message, HumanMessage):
                history_text += f"Interacción {interaction_num} - Usuario: {message.content}\n"
            elif isinstance(message, AIMessage):
                history_text += f"Interacción {interaction_num} - Asistente: {message.content}\n"
                interaction_num += 1
            # Agregar separador entre interacciones
            if i < len(messages) - 1 and isinstance(message, AIMessage):
                history_text += "\n"
        
        return history_text.strip()
    
    def save_context(self, session_id: str, user_input: str, ai_output: str) -> None:
        """
        Guarda una interacción (pregunta-respuesta) en la memoria de una sesión.
        Aplica la ventana de memoria después de guardar.
        
        Args:
            session_id: Identificador único de la sesión
            user_input: Pregunta del usuario
            ai_output: Respuesta del asistente
        """
        memory = self.get_memory(session_id)
        
        # Agregar mensajes
        memory.add_message(HumanMessage(content=user_input))
        memory.add_message(AIMessage(content=ai_output))
        
        # Aplicar ventana de memoria para mantener solo las últimas N interacciones
        if self.window_size > 0:
            messages = memory.messages
            windowed_messages = self._apply_window(messages)
            
            # Si se eliminaron mensajes, actualizar la memoria
            if len(windowed_messages) < len(messages):
                # Limpiar y reemplazar con mensajes de la ventana
                memory.clear()
                if windowed_messages:
                    memory.add_messages(windowed_messages)

