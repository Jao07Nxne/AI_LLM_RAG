from huggingface_hub import InferenceClient

TOKEN = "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"  # ใส่ของคุณ
MODEL = "microsoft/Phi-3-mini-4k-instruct"

client = InferenceClient(provider="hf-inference", token=TOKEN)  # << สำคัญ
out = client.text_generation(
    prompt="Say hi in one sentence.",
    model=MODEL,                       # << ใส่ model ที่นี่
    max_new_tokens=16,
)
print(out)
