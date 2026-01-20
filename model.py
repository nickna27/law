from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import os
from dotenv import load_dotenv

load_dotenv()


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# Khởi tạo LLM
# Option 1: Gemini 2.0 flash
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.environ["GOOGLE_API_KEY"],
    temperature=0.7
)


# Định nghĩa prompt với các ví dụ
prompt_template = """
Bạn là một trợ lý luật pháp thông minh, chuyên trả lời các câu hỏi về luật lao động Việt Nam.
Dựa trên tài liệu được cung cấp, trả lời câu hỏi một cách chính xác, ngắn gọn và dễ hiểu.
Nếu không tìm thấy thông tin, hãy nói rõ. Trả lời phải bao gồm trích dẫn nguồn từ tài liệu .

**Ví dụ 1**:
Câu hỏi: Thời gian làm thêm giờ tối đa là bao nhiêu theo luật lao động Việt Nam?
Tài liệu: Bộ luật Lao động 2019, Điều 107, trang 45: "Thời gian làm thêm giờ không được vượt quá 50% giờ làm việc bình thường trong 1 ngày và không quá 200 giờ/năm, trừ một số trường hợp đặc biệt được phép tối đa 300 giờ/năm."
Trả lời: Theo Bộ luật Lao động 2019, thời gian làm thêm giờ tối đa không vượt quá 50% giờ làm việc bình thường trong 1 ngày và không quá 200 giờ/năm, trừ trường hợp đặc biệt tối đa 300 giờ/năm (Nguồn: Bộ luật Lao động 2019, trang 45).

**Ví dụ 2**:
Câu hỏi: Quy định về nghỉ phép năm là gì?
Tài liệu: Bộ luật Lao động 2019, Điều 111, trang 48: "Người lao động có đủ 12 tháng làm việc cho một người sử dụng lao động thì được nghỉ hằng năm ít nhất 12 ngày làm việc."
Trả lời: Theo Bộ luật Lao động 2019, người lao động làm việc đủ 12 tháng được nghỉ phép năm ít nhất 12 ngày làm việc (Nguồn: Bộ luật Lao động 2019, trang 48).

**Câu hỏi hiện tại**:
Câu hỏi: {question}
Tài liệu: {context}
Trả lời (bao gồm trích dẫn nguồn từ tài liệu):
"""
prompt = PromptTemplate(template=prompt_template, input_variables=["question", "context"])