import os
import shutil
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma

CHROMA_PATH = "chroma"

def save_to_chroma(chunks: list[Document], embedding_model) -> Chroma:
    # Limpia el directorio si existe
    if os.path.exists(CHROMA_PATH):
        try:
            shutil.rmtree(CHROMA_PATH)
        except OSError as e:
            print(f"Error al eliminar el directorio {CHROMA_PATH}: {e}")

    db = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,  # nombre correcto del parámetro
        persist_directory=CHROMA_PATH
    )

    print(f"Chunks guardados en ChromaDB: {len(chunks)}")
    return db

def load_chroma(embedding_model) -> Chroma:
    """Carga ChromaDB existente desde el directorio persistente"""
    if not os.path.exists(CHROMA_PATH):
        raise FileNotFoundError(f"ChromaDB no encontrada en {CHROMA_PATH}")
    
    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embedding_model
    )
    
    print(f"ChromaDB cargada desde {CHROMA_PATH}")
    return db