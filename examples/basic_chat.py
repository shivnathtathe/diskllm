"""Simple OpenAI SDK client for a running DiskLLM server.

Start DiskLLM first:
    diskllm run qwen2.5:7b --headless
"""

from openai import OpenAI


client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="diskllm")

response = client.chat.completions.create(
    model="diskllm",
    messages=[
        {"role": "system", "content": "You are a concise assistant."},
        {"role": "user", "content": "What is DiskLLM?"},
    ],
    max_tokens=200,
)

print(response.choices[0].message.content)
