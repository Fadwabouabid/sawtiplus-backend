import requests
import json

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3:latest"

ANALYSIS_PROMPT = """
أنت مساعد خبير في التحليل الدلالي للنصوص بعدة لغات (العربية، الدارجة، الفرنسية، الإنجليزية…).

🔹 مهمتك:
- تحليل النص وإرجاع النتيجة بصيغة JSON فقط.
- يجب أن يكون JSON **بنفس لغة النص الأصلي** (إن كان النص بالعربية → الجواب بالعربية، بالدارجة → الجواب بالدارجة، بالفرنسية → الجواب بالفرنسية…).
- لا تضف أي شرح خارج JSON.

صيغة JSON المطلوبة:

{
  "summary": "",
  "topics": [],
  "key_points": [],
  "actions": [],
  "decisions": [],
  "sentiment": "",
  "interpretation": ""
}

🔹 الإرشادات:
- استخرج الموضوعات الأساسية.
- استخرج النقاط المهمة.
- استخرج القرارات والأفعال المحتملة (حتى لو كانت غير مباشرة).
- حلّل المشاعر (sentiment).
- اكتب التفسير العام للنص.

❗ مهم:
- أعد JSON فقط، دون أي كلام إضافي.
- استخدم نفس لغة المستخدم 100٪.
"""



def analyze_text_llama(text):
    prompt = ANALYSIS_PROMPT + "\n\nTexte à analyser :\n" + text

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False
    }

    response = requests.post(OLLAMA_URL, json=payload)
    data = response.json()

    raw_output = data.get("response", "")

    # Extraction JSON uniquement
    start = raw_output.find("{")
    end = raw_output.rfind("}") + 1

    json_str = raw_output[start:end]

    return json.loads(json_str)
