from groq import Groq

client = Groq(
    api_key="Your_GROQ_API_KEY"
)

print("🤖 AI Chatbot")
print("Type 'exit' to quit.\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("AI: Goodbye! 👋")
        break

    completion = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": user_input
            }
        ]
    )

    print("AI:", completion.choices[0].message.content)
    print()