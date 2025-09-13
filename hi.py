import streamlit as st
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

# --- 1. Page Configuration ---
# Set the page title, icon, and layout for a better user experience.
st.set_page_config(
    page_title="Granite Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.title("🤖 Granite 3.3B Instruct Chatbot")
st.markdown("This chatbot uses the `ibm-granite/granite-3.3-2b-instruct` model to answer your questions. Start a conversation below!")

# --- 2. Model and Tokenizer Loading ---
# Use st.cache_resource to ensure the model is loaded only once.
# This is crucial for performance as the model is several gigabytes.
@st.cache_resource
def load_model_and_tokenizer():
    """
    Loads the pretrained model and tokenizer from Hugging Face.
    Caches the objects to prevent reloading on every user interaction.
    """
    model_path = "ibm-granite/granite-3.3-2b-instruct"
    # Check for GPU availability, otherwise fall back to CPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    st.info(f"Loading model to {device}... This may take a moment.")
    
    # Load the model with appropriate settings
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map=device,
        torch_dtype=torch.bfloat16,
    )
    # Load the tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    st.success("Model loaded successfully!")
    return model, tokenizer, device

model, tokenizer, device = load_model_and_tokenizer()

# --- 3. Chat History Management ---
# Initialize chat history in Streamlit's session state if it doesn't exist.
# Session state persists across reruns of the script.
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hello! I'm a chatbot powered by Granite. How can I help you today?"}
    ]

# Display the existing chat messages from the history.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- 4. User Input and Model Generation ---
# st.chat_input creates a text input field at the bottom of the page.
if prompt := st.chat_input("What would you like to ask?"):
    # Add the user's message to the chat history and display it.
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate a response from the model.
    with st.chat_message("assistant"):
        # Use a spinner to indicate that the model is working.
        with st.spinner("Thinking..."):
            # Get the full conversation history from session state
            conversation = st.session_state.messages

            # Prepare the input for the model using the chat template
            input_ids = tokenizer.apply_chat_template(
                conversation,
                return_tensors="pt",
                add_generation_prompt=True
            ).to(device)

            # Set a seed for consistent outputs (optional)
            set_seed(42)

            # Generate the model's response
            output_sequences = model.generate(
                input_ids=input_ids,
                max_new_tokens=4096,  # Set a reasonable token limit
                do_sample=True,      # Enable sampling for more diverse responses
                temperature=0.7,
                top_k=50,
                top_p=0.95,
            )

            # Decode the generated tokens into a string, skipping special tokens
            # and the original input text.
            prediction = tokenizer.decode(
                output_sequences[0, input_ids.shape[1]:],
                skip_special_tokens=True
            )
            
            # Display the model's response
            st.markdown(prediction)

    # Add the assistant's response to the chat history for context in future turns.
    st.session_state.messages.append({"role": "assistant", "content": prediction})
