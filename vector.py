from langchain_community.vectorstores import FAISS
from model import embeddings
import os
from dotenv import load_dotenv

load_dotenv()

def create_vector_store(documents):
    """Tạo và lưu vector store từ các đoạn tài liệu."""
    if not documents:
        raise ValueError("Danh sách tài liệu rỗng, không thể tạo vector store.")
    
    try:
        vector_store = FAISS.from_documents(documents, embeddings)
        vector_store.save_local("faiss_index")
        print("Đã tạo và lưu vector store thành công.")
        return vector_store
    except Exception as e:
        raise RuntimeError(f"Lỗi khi tạo vector store: {str(e)}")

def load_vector_store():
    """Tải vector store từ đĩa nếu tồn tại, nếu không trả về None."""
    if os.path.exists("faiss_index"):
        try:
            return FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)
        except Exception as e:
            print(f"Lỗi khi tải vector store: {str(e)}")
            return None
    return None

def query_to_vector(query):
    """Chuyển query thành vector embedding."""
    try:
        return embeddings.embed_query(query)
    except Exception as e:
        raise RuntimeError(f"Lỗi khi tạo embedding cho query: {str(e)}")

def retrieve_documents(vector_store, query, k=5 ):
    """Tìm kiếm top k tài liệu liên quan đến query."""
    if not vector_store:
        raise ValueError("Vector store không tồn tại.")
    retriever = vector_store.as_retriever(search_kwargs={"k": k})
    docs = retriever.get_relevant_documents(query)
    return docs