from google import genai

api_key="YOUR_GEMINI_API_KEY"

client = genai.Client(api_key=api_key)

response = client.models.generate_content(
    model="gemini-3.5-flash",
    contents="Say only the word Hello."
)

print(response.text)