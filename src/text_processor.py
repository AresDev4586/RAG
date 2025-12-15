import os
from pathlib import Path
from typing import Tuple
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

DOCUMENTS_PATH = "docs"
#----------------------------------------------------------
def get_chunking_params(file_size_mb: float, threshold_mb: float = 5.0) -> Tuple[int, int]:
    """
    Determina los parámetros de chunking según el tamaño del archivo.
    
    Args:
        file_size_mb: Tamaño del archivo en megabytes
        threshold_mb: Umbral en MB para decidir entre chunks grandes o pequeños (default: 5.0)
    
    Returns:
        Tuple[int, int]: (chunk_size, chunk_overlap)
    """
    if file_size_mb >= threshold_mb:
        # Archivos grandes: chunks más pequeños para mejor procesamiento
        chunk_size = 800
        chunk_overlap = 100
    else:
        # Archivos pequeños/medianos: chunks más grandes para mejor contexto
        chunk_size = 1500
        chunk_overlap = 200
        
    chunk_size = 1500
    chunk_overlap = 200
    
    return chunk_size, chunk_overlap
#----------------------------------------------------------
def get_file_size_mb(file_path: str) -> float:
    """
    Obtiene el tamaño de un archivo en megabytes.
    
    Args:
        file_path: Ruta al archivo
    
    Returns:
        float: Tamaño del archivo en MB
    """
    return os.path.getsize(file_path) / (1024 * 1024)
#----------------------------------------------------------
def chunks_pdfs(threshold_mb: float = 5.0) -> list[Document]:
    """
    Procesa todos los PDFs en la carpeta docs aplicando chunking adaptativo
    según el tamaño de cada archivo.
    
    Args:
        threshold_mb: Umbral en MB para decidir entre chunks grandes o pequeños (default: 5.0)
    
    Returns:
        list[Document]: Lista de documentos chunked
    """
    docs_path = Path(DOCUMENTS_PATH)
    chunks = []
    
    # Procesar cada archivo PDF individualmente
    pdf_files = list(docs_path.glob("*.pdf"))
    
    for pdf_file in pdf_files:
        try:
            # Obtener tamaño del archivo
            file_size_mb = get_file_size_mb(str(pdf_file))
            
            # Determinar parámetros de chunking según el tamaño
            chunk_size, chunk_overlap = get_chunking_params(file_size_mb, threshold_mb)
            
            # Cargar el documento
            document_loader = PyPDFLoader(str(pdf_file))
            documents = document_loader.load()
            
            # Crear text splitter con parámetros adaptativos
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                length_function=len,
                add_start_index=True,
            )
            
            # Chunkear los documentos
            chunks = text_splitter.split_documents(documents)
            
            # Agregar metadata sobre el archivo fuente y tamaño
            for chunk in chunks:
                if "source" not in chunk.metadata:
                    chunk.metadata["source"] = str(pdf_file.name)
                chunk.metadata["file_size_mb"] = round(file_size_mb, 2)
                chunk.metadata["chunk_size"] = chunk_size
                chunk.metadata["chunk_overlap"] = chunk_overlap
            
            chunks.extend(chunks)
            
            print(f"Procesado: {pdf_file.name} ({file_size_mb:.2f} MB) - "
                  f"Chunks: {len(chunks)} (size={chunk_size}, overlap={chunk_overlap})")
        
        except Exception as e:
            print(f"Error procesando {pdf_file.name}: {str(e)}")
            continue
    
    return chunks
