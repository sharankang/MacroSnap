from dotenv import load_dotenv
import os
import base64
load_dotenv()
from groq import Groq

api_key = os.environ.get("GROQ_API_KEY")
client = Groq(api_key=api_key)

with open("/Users/archijain/Downloads/macrosnap/venv/lib/python3.14/site-packages/matplotlib/mpl-data/sample_data/logo2.png", "rb") as image_file:
    base64_image = base64.b64encode(image_file.read()).decode("utf-8")

try:
    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is this?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}",
                        },
                    },
                ],
            }
        ],
        temperature=0.2,
    )
    print(response.choices[0].message.content)
except Exception as e:
    import traceback
    traceback.print_exc()
