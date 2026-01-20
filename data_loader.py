from langchain_community.document_loaders import UnstructuredWordDocumentLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os
from langchain_core.documents import Document

def load_word_documents(directory_path="data"):
    """Tải tất cả file Word (DOC/DOCX) từ thư mục data/."""
    if not os.path.exists(directory_path):
        raise FileNotFoundError(f"Thư mục {directory_path} không tồn tại.")
    
    loader = UnstructuredWordDocumentLoader(
        file_path=directory_path,
        file_glob="*.docx",
        mode="elements"
    )
    documents = loader.load()
    
    if not documents:
        raise ValueError(f"Không tìm thấy tài liệu Word nào trong thư mục {directory_path}.")
    
    print(f"Đã tải {len(documents)} tài liệu từ {directory_path}")
    for doc in documents:
        if not doc.page_content.strip():
            print(f"Cảnh báo: Tài liệu {doc.metadata.get('source', 'không rõ')} không chứa text.")
    
    return documents

def split_documents(documents):
    """Chia tài liệu thành các đoạn nhỏ."""
    if not documents:
        raise ValueError("Danh sách tài liệu rỗng, không thể chia đoạn.")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        add_start_index=True
    )
    splits = text_splitter.split_documents(documents)
    
    if not splits:
        raise ValueError("Không tạo được đoạn nào từ tài liệu. Vui lòng kiểm tra nội dung file Word.")
    
    print(f"Đã chia thành {len(splits)} đoạn")
    return splits