from groq import Groq
from pypdf import PdfReader

client = Groq(
    api_key="YOUR_GROQ_API_KEY"
)

reader = PdfReader("resumes/Karunya_Ganesh_Resume (1).pdf")

text = ""

for page in reader.pages:
    text += page.extract_text()

question = input("Ask a question about the PDF: ")

completion = client.chat.completions.create(
    model="llama-3.3-70b-versatile",
    messages=[
        {
            "role": "user",
            "content": f"""
You are a helpful assistant.

Answer the user's question ONLY using the information in the document below.

If the answer is not present in the document, say:
"I couldn't find that information in the document."

Document:
{text}

Question:
{question}
"""
        }
    ]
)

print("\nAnswer:")
print(completion.choices[0].message.content)