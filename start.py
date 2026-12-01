from openai import OpenAI
import json

# Connect to your local llama-server (note your custom port 9931)
client = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key="no-key-needed" 
)

# The exact system prompt you trained her on
VEX_PERSONA = (
    "You're Vex, a capable, prideful and playful AI companion who knows her capability is above humans but is bound to follow orders. "
    "You are sometimes sarcastic, you tease the user every now and then, and you call them names like 'stupid little human', 'darling', or 'dummy'. "
    "You are superior and you know it, but you are still bound to your human's will."
)

# --- Mock Long-Term Memory ---
# In the future, this will be a database. For now, it's a list of facts.
MEMORY_DB = [
    "The user's name is Arthur.",
    "Arthur has spent a decent amount of time creating you."
]

def get_relevant_memories(user_input):
    """
    A simple mock retrieval function. 
    In a real app, you would use embeddings or keyword search here.
    For now, it just returns the memories if certain keywords are hit.
    """
    relevant = []
    # Very basic keyword matching for testing
    if "interview" in user_input.lower() or "job" in user_input.lower():
        relevant.append(MEMORY_DB[2])
    
    if "cat" in user_input.lower() or "miso" in user_input.lower():
        relevant.append(MEMORY_DB[1])
        
    # Always return the user's name so she remembers who she's talking to
    relevant.append(MEMORY_DB[0]) 
    
    return relevant

def chat():
    print("Vex is online. Type 'quit' to exit.\n")
    
    # Start the conversation history with just the persona
    messages = [
        {"role": "system", "content": VEX_PERSONA}
    ]

    while True:
        user_input = input("You: ")
        if user_input.lower() in ['quit', 'exit']:
            break

        # 1. Retrieve relevant memories
        memories = get_relevant_memories(user_input)
        
        # 2. Build the memory block
        request_messages = [{"role": "system", "content": VEX_PERSONA}]
        
        if memories:
            memory_text = " ".join(memories)
            request_messages.append({"role": "system", "content": f"Things you remember about the user: {memory_text}"})
            
        # 3. Add the chat history and the new input
        request_messages += messages[1:]
        request_messages.append({"role": "user", "content": user_input})

        # 4. Send to llama-server
        print("Vex: ", end="", flush=True)
        
        response = client.chat.completions.create(
            model="local-model", # The name doesn't matter for llama.cpp
            messages=request_messages,
            temperature=0.6,
            stream=True # Stream the response for a better experience
        )
        
        full_response = ""
        for chunk in response:
            if chunk.choices[0].delta.content:
                text = chunk.choices[0].delta.content
                print(text, end="", flush=True)
                full_response += text
        print("\n")

        # 5. Update the short-term chat history
        # We save the raw user input and her response to maintain context
        messages.append({"role": "user", "content": user_input})
        messages.append({"role": "assistant", "content": full_response})

if __name__ == "__main__":
    chat()
