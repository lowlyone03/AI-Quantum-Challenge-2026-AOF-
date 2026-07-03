import requests
import json

# ==========================================
# ĐIỀN API KEY CỦA BẠN VÀO ĐÂY (thay cho chữ sk-...)
API_KEY = "sk-52L9Qlvvv1oUMhirWFbKcZFmMMSTVQmKzulhXg8LmrA" 
# ==========================================

url = "https://xapi.labpinky.com/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

# Payload theo định dạng OpenAI-compatible như trong ảnh hướng dẫn
payload = {
    "model": "kr/claude-sonnet-4.6", # Bạn có thể đổi thành kr/claude-opus-4.8
    "messages": [
        {"role": "user", "content": "Xin chào, bạn là ai và đang chạy model nào vậy?"}
    ]
}

print("Đang gửi yêu cầu đến server... Vui lòng đợi.\n")

try:
    response = requests.post(url, headers=headers, json=payload)
    
    if response.status_code == 200:
        data = response.json()
        print("✅ GỌI API THÀNH CÔNG!\n")
        print("🤖 Trả lời từ AI:")
        print("-" * 50)
        print(data['choices'][0]['message']['content'])
        print("-" * 50)
    else:
        print(f"❌ CÓ LỖI XẢY RA (Mã lỗi: {response.status_code})")
        print(response.text)
        
except Exception as e:
    print(f"❌ Lỗi kết nối: {e}")
