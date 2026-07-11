from groq import Groq
from pypdf import PdfReader

client = Groq(
    api_key="YOUR_GROQ_API_KEY"
)

reader = PdfReader("resumes/Karunya_Ganesh_Resume (1).pdf")

text = ""

for page in reader.pages:
    text += page.extract_text()

completion = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role": "user",
            "content": f"""
You are an HR recruiter.

Analyze this resume.

Give:
1. Strengths
2. Weaknesses
3. Missing Skills
4. Suggestions for Improvement

Resume:

{text}
"""
        }
    ]
)

print(completion.choices[0].message.content)