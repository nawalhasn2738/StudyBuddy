import os
from huggingface_hub import InferenceClient

# You can get a FREE token by signing up at https://huggingface.co/join
# And then going to https://huggingface.co/settings/tokens to generate a "Read" token
API_TOKEN = os.environ.get("HF_TOKEN", "YOUR_HF_TOKEN_HERE")

def query_study_buddy(prompt):
    # This uses the Zephyr 7B Beta model, a popular FREE and powerful model for chatbots
    client = InferenceClient("HuggingFaceH4/zephyr-7b-beta", token=API_TOKEN)
    
    # We instruct the model to act as a study buddy
    messages = [
        {"role": "system", "content": "You are a helpful, smart, and encouraging Study Buddy. Answer the student's question clearly."},
        {"role": "user", "content": prompt}
    ]
    
    try:
        response = client.chat_completion(
            messages=messages,
            max_tokens=250,
            temperature=0.7
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Error: {e}"

if __name__ == "__main__":
    print("Welcome to your FREE Hugging Face StudyBuddy!")
    print("Type 'quit' to exit.")
    print("-" * 50)
    
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ['quit', 'exit']:
            break
            
        print("StudyBuddy is thinking...")
        answer = query_study_buddy(user_input)
        print(f"\nStudyBuddy:\n{answer}")
