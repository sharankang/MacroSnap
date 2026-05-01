from dotenv import load_dotenv
import os
import requests
load_dotenv()

api_key = os.environ.get("GROQ_API_KEY")
url = "https://api.groq.com/openai/v1/models"
headers = {"Authorization": f"Bearer {api_key}"}

r = requests.get(url, headers=headers)
models = r.json()
for m in models.get('data', []):
    print(m['id'])
