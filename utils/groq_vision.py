import base64
import json
import re
from typing import Optional

def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def get_groq_client(api_key: str):
    from groq import Groq
    if not api_key or api_key.startswith("gsk_your"):
        return None
    return Groq(api_key=api_key)

def analyze_fridge_vision(image_path: str, api_key: str) -> Optional[dict]:
    """
    Sends the fridge image to Groq Vision.
    Returns a dict with 'ingredients' (list) and 'recipes' (list of dicts).
    """
    client = get_groq_client(api_key)
    if not client:
        return None
        
    base64_image = encode_image(image_path)
    
    prompt = (
        "You are an expert chef and computer vision AI. Look at this image of an open fridge or ingredients. "
        "1. List all the clear ingredients you can see. "
        "2. Suggest 3 to 5 practical recipes that can be made primarily using these ingredients. "
        "Return the response ONLY as a valid JSON object with the following schema, and no other text or markdown:\n"
        "{\n"
        '  "ingredients": ["apple", "milk", ...],\n'
        '  "recipes": [\n'
        '    {\n'
        '      "name": "Recipe Name",\n'
        '      "time_min": 15,\n'
        '      "tags": ["healthy", "quick"],\n'
        '      "instructions": ["Step 1", "Step 2", "Step 3"]\n'
        '    }\n'
        "  ]\n"
        "}"
    )
    
    try:
        response = client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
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
        
        raw_content = response.choices[0].message.content
        # Extract JSON if it's wrapped in markdown blocks
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw_content, re.DOTALL)
        if match:
            raw_content = match.group(1)
            
        return json.loads(raw_content)
    except Exception as e:
        print(f"Groq Vision Error (Fridge): {e}")
        return None

def analyze_plate_vision(image_path: str, api_key: str) -> Optional[dict]:
    """
    Sends the meal plate image to Groq Vision.
    Returns a dict with 'items' (list of dicts) and 'totals' (dict).
    """
    client = get_groq_client(api_key)
    if not client:
        return None
        
    base64_image = encode_image(image_path)
    
    prompt = (
        "You are an expert nutritionist AI. Analyze the food on this plate. "
        "List every distinct food item you can identify. For each item, estimate its portion size in grams, "
        "and estimate its nutritional value (calories, protein in grams, carbs in grams, fat in grams). "
        "Also calculate the total macros for the entire meal. "
        "Return the response ONLY as a valid JSON object with the following schema, and no other text:\n"
        "{\n"
        '  "items": [\n'
        '    {\n'
        '      "food": "Grilled Salmon",\n'
        '      "portion_g": 150,\n'
        '      "calories": 310,\n'
        '      "protein_g": 30,\n'
        '      "carbs_g": 0,\n'
        '      "fat_g": 20,\n'
        '      "confidence": 0.95\n'
        '    }\n'
        "  ],\n"
        '  "totals": {\n'
        '    "calories": 310,\n'
        '    "protein_g": 30,\n'
        '    "carbs_g": 0,\n'
        '    "fat_g": 20\n'
        '  }\n'
        "}"
    )
    
    try:
        response = client.chat.completions.create(
            model="meta-llama/llama-4-scout-17b-16e-instruct",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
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
        
        raw_content = response.choices[0].message.content
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw_content, re.DOTALL)
        if match:
            raw_content = match.group(1)
            
        return json.loads(raw_content)
    except Exception as e:
        print(f"Groq Vision Error (Plate): {e}")
        return None
