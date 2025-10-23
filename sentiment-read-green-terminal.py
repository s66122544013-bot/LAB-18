# นำเข้าไลบรารีที่ใช้ในโปรแกรม
import ollama  # ไลบรารีสำหรับติดต่อกับโมเดล AI ของ Ollama
from langchain.prompts import PromptTemplate  # เครื่องมือสร้างโครงสร้างของคำสั่ง (Prompt)

# --- [เปลี่ยนแปลงจุดสำคัญ] ---
# ตั้งค่า Prompt ใหม่
# สั่งให้ AI ทำการวิเคราะห์ (Sentiment)
# จากนั้นให้ "ระบุคำตอบ" และ "อธิบายเหตุผล" แบบยาวๆ
prompt_template = PromptTemplate.from_template(
    """
    [System Instructions]
    You are an AI assistant specialized in evaluating sentiment. 
    Your job is to determine whether a given sentence is positive, negative, or neutral.

    [Response Guidelines]
    1.  First, you MUST state the sentiment using one of these exact labels: 
        [green] (for positive)
        [red] (for negative)
        [neutral] (for unclear or objective)
    2.  After stating the label, you MUST provide a detailed, comprehensive explanation 
        for your choice. 
    3.  Analyze the keywords, context, and overall tone of the sentence in your explanation.

    [User Query]
    - Sentence: {input}

    [Example Response]
    - Input: "I love this robot!"
    - Output: 
        [green]
        I classified this sentence as positive (green) primarily because of the 
        strong, positive verb "love". This word indicates a deep sense of 
        affection and approval for the robot. The sentence is a clear 
        expression of positive emotion.

    - Input: "This robot is terrible."
    - Output:
        [red]
        I classified this sentence as negative (red) due to the use of the 
        strong negative adjective "terrible". This word clearly expresses 
        dissatisfaction, poor performance, or a strong dislike for the robot.

    - Input: "The robot is on the table."
    - Output:
        [neutral]
        I classified this sentence as neutral because it simply states a fact 
        or an observation. There are no words that express emotion, opinion, 
        or judgment (either positive or negative). It is a purely 
        descriptive statement.

    [Your Turn]
    - Sentence: {input}
    [AI Response]
    """
)

# ฟังก์ชันสำหรับรับข้อความตอบกลับจาก AI ทีละส่วน (streaming response)
# (ใช้แบบ 'yield' เพื่อให้แสดงผลข้อความยาวๆ ได้ทันที)
def model_response_generator(input_text, chat_history):
    # ปรับแต่งข้อความตาม Prompt Template
    formatted_prompt = prompt_template.format(input=input_text)
    
    # เราจะส่งแค่ prompt ที่จัดรูปแบบแล้วไป
    messages_to_send = [{"role": "user", "content": formatted_prompt}]

    # สนทนากับโมเดล
    stream = ollama.chat(
        model="gemma3:4b",  # ใช้โมเดลจาก Ollama
        messages=messages_to_send,
        stream=True,  # เปิดใช้งานการสตรีมข้อมูลทีละส่วน
    )

    # วนลูปเพื่อส่งคืนข้อความทีละส่วน
    for chunk in stream:
        yield chunk["message"]["content"]  # ส่งคืน (yield) ข้อความทีละส่วน

# ประวัติการสนทนา
messages = []

# ต้อนรับผู้ใช้
print("ยินดีต้อนรับสู่ระบบวิเคราะห์ความรู้สึก (แบบละเอียด)!")
print("คุณสามารถพิมพ์ประโยค หรือ 'exit' เพื่อออกจากโปรแกรม.")

# วนลูปเพื่อสนทนากับผู้ใช้
while True:
    # รับข้อความจากผู้ใช้
    user_input = input("\nคุณ: ")

    # ตรวจสอบคำสั่งออกจากโปรแกรม
    if user_input.lower() == "exit":
        print("ขอบคุณที่ใช้บริการ!")
        break

    # เพิ่มข้อความผู้ใช้ลงในประวัติ
    messages.append({"role": "user", "content": user_input})

    # รับคำตอบจาก AI แบบทีละส่วน (streaming)
    print("\nAI: ", end="", flush=True)  # พิมพ์ "AI: " โดยไม่ขึ้นบรรทัดใหม่
    
    full_response = ""  # ตัวแปรสำหรับเก็บข้อความที่ได้รับทั้งหมด
    
    # เรียกใช้ generator และวนลูปรับค่าทีละส่วน
    response_generator = model_response_generator(user_input, messages)
    for chunk in response_generator:
        print(chunk, end="", flush=True)  # พิมพ์ข้อความทีละส่วนทันที
        full_response += chunk  # สะสมข้อความ
    
    print() # ขึ้นบรรทัดใหม่เมื่อ AI ตอบจบ
    
    # เพิ่มคำตอบจาก AI ลงในประวัติ
    messages.append({"role": "assistant", "content": full_response})
