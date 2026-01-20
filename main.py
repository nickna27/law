from data_loader import load_word_documents, split_documents
from vector import create_vector_store, load_vector_store, retrieve_documents
from model import llm, prompt
from langchain.chains import RetrievalQA
import os

def initialize_rag_pipeline(directory_path="data"):
    """Khởi tạo pipeline RAG."""
    # Kiểm tra vector store đã tồn tại chưa
    vector_store = load_vector_store()
    if vector_store is None:
        try:
            # Tải và chia đoạn tài liệu
            documents = load_word_documents(directory_path)
            splits = split_documents(documents)
            # Tạo vector store
            vector_store = create_vector_store(splits)
        except Exception as e:
            raise RuntimeError(f"Lỗi khi khởi tạo pipeline: {str(e)}")
    
    # Tạo chain RAG
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_kwargs={"k":  5}),
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True
    )
    return qa_chain

def get_answer(qa_chain, question):
    """Trả lời câu hỏi và trả về câu trả lời cùng tài liệu nguồn."""
    try:
        result = qa_chain({"query": question})
        answer = result["result"]
        source_docs = result["source_documents"]
        return answer, source_docs
    except Exception as e:
        raise RuntimeError(f"Lỗi khi trả lời câu hỏi: {str(e)}")