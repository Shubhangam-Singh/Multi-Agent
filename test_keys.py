import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

print("Testing Gemini...")
g = OpenAI(
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
    api_key=os.environ["GEMINI_API_KEY"],
)
r = g.chat.completions.create(
    model="gemini-3.1-flash-lite",
    messages=[{"role": "user", "content": "Reply with exactly: GEMINI OK"}],
)
print(r.choices[0].message.content)

if os.getenv("DEEPSEEK_API_KEY"):
    print("Testing DeepSeek...")
    d = OpenAI(base_url="https://api.deepseek.com",
               api_key=os.environ["DEEPSEEK_API_KEY"])
    r = d.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": "Reply with exactly: DEEPSEEK OK"}],
    )
    print(r.choices[0].message.content)
else:
    print("DeepSeek key blank — skipping (fine for now)")
