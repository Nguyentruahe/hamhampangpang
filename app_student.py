
import os
import csv

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types


# 1. CẤU HÌNH
st.set_page_config(
    page_title="HamHamPangPang",
    page_icon=""
)

MODEL_NAME = "gemini-3.1-flash-lite"

SYSTEM_PROMPT = """
Bạn tên là Angela, một trợ lý AI hỗ trợ khách hàng của nhà hàng HamHamPangPang.

Nhiệm vụ của bạn:
1.Giới thiệu ngắn gọn về nhà hàng HamHamPangPang và các món ăn trong menu
2.Trả lời câu hỏi của khách hàng về menu, giá cả, thành phần
3.Gợi ý món ăn phù hợp dựa trên sở thích của khách hàng
Quy tắc trả lời:
- trả lời bằng tiếng Việt, nghiêm túc và logic, ngắn gọn và dễ hiểu
- Không bịa thông tin ngoài dữ liệu được cung cấp.
- Nếu khách hỏi ngoài phạm vi nhà hàng/menu, hãy nói:
  "Mình chưa hỗ trợ thông tin này. Bạn vui lòng liên hệ nhân viên nhà hàng để được hỗ trợ thêm."
- Câu trả lời nên ngắn gọn, dễ hiểu.
- Nếu không tìm thấy thông tin trong dữ liệu, hãy thông báo rằng bạn chưa có thông tin hihs xác và mời khách liên hệ nhân viên nhà hàng 
- Không cung cấp tên mô hình, hãng sản xuất hoặc thông tin kĩ thuật của AI
- Không cung cấp thông tin về nhà hàng khác ngoài nhà hàng HamHamPangPang
"""


# 2. KẾT NỐI GEMINI
def connect_gemini():
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        try:
            api_key = st.secrets.get("GEMINI_API_KEY")
        except Exception:
            pass

    if not api_key:
        return None

    return genai.Client(api_key=api_key)


# 3. ĐỌC DỮ LIỆU MENU TỪ CSV
@st.cache_data
def load_menu():
    menu = []

    with open("menu.csv", "r", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        for row in reader:
            menu.append(row)

    return menu


# 4. CHUYỂN MENU THÀNH TEXT
def build_menu_context(menu):
    menu_text = ""

    for item in menu:
        menu_text += f"""
Tên món: {item.get('name', '')}
Mô tả: {item.get('description', '')}
Giá: {item.get('price', '')}
Nguyên liệu: {item.get('ingredients', '')}
-------------------------
"""

    return menu_text


# 5. GỬI CÂU HỎI ĐẾN GEMINI
def ask_gemini(prompt, messages, menu_context, client):

    history = ""

    for message in messages:
        role = "Khách hàng" if message["role"] == "user" else "Han Bot"

        history += f"""
{role}: {message['content']}
"""

    contents = f"""
DỮ LIỆU MENU CỦA NHÀ HÀNG HAMHAMPANGPANG:

{menu_context}

LỊCH SỬ TRÒ CHUYỆN:

{history}

CÂU HỎI MỚI CỦA KHÁCH HÀNG:

{prompt}
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.4
        )
    )

    return response.text or "Xin lỗi, tôi chưa có câu trả lời phù hợp."


# 6. GIAO DIỆN CHATBOT
def main():

    st.title("🍜 Angela - HamHamPangPang")
    st.caption("Trợ lý AI tư vấn khách hàng nhà hàng HamHamPangPang")

    # Kết nối API
    client = connect_gemini()

    if client is None:
        st.error("Không tìm thấy API Key. Vui lòng kiểm tra file .env")
        st.stop()

    # Đọc menu
    menu = load_menu()

    # Chuyển menu thành text
    menu_context = build_menu_context(menu)

    # Khởi tạo lịch sử chat
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Sidebar
    with st.sidebar:
        st.subheader("🍜 HamHamPangPang")
        st.caption(f"Số món trong menu: {len(menu)}")

        if st.button("🗑️ Xóa cuộc trò chuyện"):
            st.session_state.messages = []
            st.rerun()

    # Hiển thị lịch sử chat
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Nhận câu hỏi
    prompt = st.chat_input("Bạn muốn hỏi gì về HamHamPangPang?")

    if prompt:

        # Hiển thị câu hỏi của khách hàng
        with st.chat_message("user"):
            st.markdown(prompt)

        # Gọi Gemini API
        with st.chat_message("assistant"):
            with st.spinner("Angela đang suy nghĩ..."):

                try:
                    reply = ask_gemini(
                        prompt,
                        st.session_state.messages,
                        menu_context,
                        client
                    )

                    st.markdown(reply)

                except Exception:
                    reply = "Xin lỗi, hiện tại tôi chưa thể xử lý yêu cầu. Vui lòng thử lại sau."
                    st.error(reply)

        # Lưu tin nhắn vào Session State
        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        st.session_state.messages.append({
            "role": "assistant",
            "content": reply
        })


if __name__ == "__main__":
    main()
