import streamlit as st
from main import initialize_rag_pipeline, get_answer

# Cache pipeline để tối ưu hiệu suất
@st.cache_resource
def load_rag_pipeline():
    try:
        return initialize_rag_pipeline("data")
    except Exception as e:
        st.error(f"Lỗi khi khởi tạo pipeline: {str(e)}")
        return None

# Khởi tạo pipeline
qa_chain = load_rag_pipeline()

# Tiêu đề ứng dụng
st.title("Chatbot Luật Lao Động Việt Nam")
st.write("Hỏi bất kỳ câu hỏi nào về luật lao động Việt Nam. Chatbot sẽ trả lời dựa trên các điều khoản luật.")

# Lưu lịch sử trò chuyện dạng list[dict]
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Hiển thị lịch sử trò chuyện
def display_history(history):
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

display_history(st.session_state.chat_history)

# Kiểm tra pipeline trước khi xử lý
if qa_chain is None:
    st.error("Không thể khởi tạo chatbot. Vui lòng kiểm tra thư mục `data/` và API key.")
else:
    # Nhập câu hỏi mới
    user_input = st.chat_input("Hỏi tôi bất cứ điều gì về Luật Lao động Việt Nam...")

    if user_input:
        # Hiển thị tin nhắn người dùng
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # Gọi pipeline để lấy câu trả lời
        try:
            response, source_docs = get_answer(qa_chain, user_input)

            # Lưu và hiển thị phản hồi từ chatbot với hiệu ứng
            st.session_state.chat_history.append({"role": "assistant", "content": response})
            with st.chat_message("assistant"):
                full_res = ""
                holder = st.empty()
                if response and isinstance(response, str):
                    for word in response.split():
                        full_res += word + " "

                        holder.markdown(full_res + "▋")
                holder.markdown(full_res)

        except Exception as e:
            st.error(f"Lỗi khi xử lý câu hỏi: {str(e)}")

# Nút xóa lịch sử chat
if st.sidebar.button(" Xóa lịch sử"):
    st.session_state.chat_history.clear()
    st.rerun()