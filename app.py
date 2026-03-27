from flask import Flask, request, jsonify, render_template
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

app = Flask(__name__)

# ----------------------------------------------------------------------------
# Initialization: Load Model and Tokenizer once when the server starts
# ----------------------------------------------------------------------------
MODEL_NAME = "microsoft/DialoGPT-small"
print(f"Loading {MODEL_NAME}... (this might take a minute on first run)")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME)

# Simple memory variables to store the conversation history
# Note: In a real production app, you would store this per-user in a database!
chat_history_ids = None
exchange_count = 0

@app.route('/')
def home():
    # Renders our modern ChatGPT-style frontend from the templates/ folder
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    global chat_history_ids, exchange_count
    
    try:
        # Get JSON data from the user request
        data = request.get_json()
        if not data or 'message' not in data:
            return jsonify({"error": "Please provide a 'message' in JSON format"}), 400
            
        user_message = data['message']
        
        # 1. Encode the new user message and add the end-of-sentence token
        new_user_input_ids = tokenizer.encode(user_message + tokenizer.eos_token, return_tensors='pt')
        
        # 2. Append the new user input tokens to the chat history (if any exists)
        if chat_history_ids is not None:
            bot_input_ids = torch.cat([chat_history_ids, new_user_input_ids], dim=-1)
        else:
            bot_input_ids = new_user_input_ids
            
        # 3. Generate a response from the model
        chat_history_ids = model.generate(
            bot_input_ids,
            max_length=1000,
            pad_token_id=tokenizer.eos_token_id
        )
        
        # 4. Decode ONLY the bot's newly generated response 
        # (we slice the output array starting after the bot_input_ids length)
        reply_tokens = chat_history_ids[:, bot_input_ids.shape[-1]:]
        reply = tokenizer.decode(reply_tokens[0], skip_special_tokens=True)
        
        # 5. Maintain simple conversation memory (keep last 5 exchanges max)
        exchange_count += 1
        if exchange_count >= 5:
            # Reset history if it gets too long, otherwise it eats up memory and context limits
            chat_history_ids = None
            exchange_count = 0
            
        return jsonify({"reply": reply})
        
    except Exception as e:
        # Handle unexpected errors safely so the server doesn't completely crash
        print(f"Error during chat generation: {e}")
        return jsonify({"error": f"An internal error occurred: {str(e)}"}), 500

if __name__ == '__main__':
    # Start the local development server on port 5000
    print("Starting Flask server on port 5000...")
    app.run(host='0.0.0.0', port=5000, debug=True)
