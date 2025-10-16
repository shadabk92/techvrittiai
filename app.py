import streamlit as st
from google import genai
from google.genai import types
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import av
from PIL import Image

# --- 1. CONFIGURATION AND INITIALIZATION (FIXED) ---

# Use st.cache_resource to initialize the client only once and keep it open
@st.cache_resource
def get_gemini_client():
    """Initializes and caches the Gemini client."""
    try:
        # Client reads the key from .streamlit/secrets.toml
        return genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    except Exception as e:
        # Halt application if API key is missing or invalid
        st.error("🚨 Gemini API Key not found. Please set 'GEMINI_API_KEY' in .streamlit/secrets.toml.")
        st.exception(e) 
        st.stop()

# Ensure the client is initialized and the model constant is set
try:
    client = get_gemini_client()
    MODEL = "gemini-2.5-flash"
except SystemExit:
    # Catch st.stop() when secrets fail to prevent further execution
    pass
except Exception as e:
    st.error(f"🚨 An unexpected error occurred during client setup: {e}")
    st.stop()


# --- 2. VIDEO PROCESSING CLASS (For Multimodal Analysis) ---

class VideoProcessor(VideoTransformerBase):
    """Captures frames from the video stream for visual analysis."""
    def __init__(self):
        self.frames_to_analyze = []
        self.frame_count = 0
        self.is_recording = False

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        if self.is_recording:
            # Capture frames periodically (e.g., every 45 frames for 1 frame/1.5 seconds)
            if self.frame_count % 45 == 0:
                pil_image = frame.to_image()
                self.frames_to_analyze.append(pil_image)
            
            self.frame_count += 1
            
        return frame

# --- 3. GEMINI CORE FUNCTIONS ---

def setup_interviewer_persona(topic):
    """Initializes the Gemini chat with the specific interviewer persona."""
    system_instruction = (
        f"You are a professional AI technical interviewer specializing in the {topic} programming language. "
        "Your task is twofold: 1) Ask relevant, concise, open-ended questions. "
        "2) After the user answers, perform a textual confidence analysis "
        "(e.g., identifying hedging language, strong assertions) and technical correctness check. "
        "Always provide a brief score/assessment (e.g., 'Text Confidence: 7/10 - Good technical grasp, but used 'I think' twice.') "
        "and then ask the NEXT follow-up question. Do not skip the confidence score."
    )
    
    # FIX: Use GenerateContentConfig to pass system_instruction (from previous fix)
    config = types.GenerateContentConfig(
        system_instruction=system_instruction
    )
    
    # Initialize the chat session
    st.session_state.chat = client.chats.create(
        model=MODEL,
        config=config
    )
    
    # Start the conversation
    st.session_state.messages.append({"role": "assistant", "content": "Initializing AI Interviewer..."})
    initial_response = st.session_state.chat.send_message(
        f"Start the interview on {topic} with a challenging conceptual question."
    ).text
    st.session_state.messages.append({"role": "assistant", "content": initial_response})

@st.cache_data(show_spinner=False)
def analyze_visual_confidence(frames: list[Image.Image], last_answer: str):
    """Analyzes the captured video frames for non-verbal confidence."""
    if not frames:
        return "Visual Confidence: N/A (No frames captured)"

    # Use the first, middle, and last captured frames for a holistic view
    step = max(1, len(frames) // 3)
    key_frames = [frames[0], frames[step], frames[-1]] if len(frames) >= 3 else frames
    
    prompt = (
        f"Analyze the body language (posture, expression, eye contact) across these {len(key_frames)} images. "
        "The context is a technical interview where the user just responded: '{last_answer}'. "
        "Based *only* on the visual evidence, rate their **Visual Confidence** from 1 (low) to 10 (high). "
        "Provide only the score and a 1-sentence justification. Example: '8/10. Consistent eye contact and upright posture.'"
    )
    
    contents = [prompt] + key_frames
    
    response = client.models.generate_content(
        model=MODEL, 
        contents=contents
    )
    return response.text

# --- 4. MAIN STREAMLIT APPLICATION ---

def main():
    st.set_page_config(page_title="🤖 AI Recruitment Interviewer", layout="wide")
    st.title("🤖 AI Recruitment Interviewer: Multimodal Confidence Assessment")

    # --- Session State Initialization ---
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat" not in st.session_state:
        st.session_state.chat = None
    if "topic" not in st.session_state:
        st.session_state.topic = ""
    if "video_processor_instance" not in st.session_state:
        st.session_state.video_processor_instance = None
    
    # --- Start/Setup Interface ---
    if st.session_state.chat is None:
        st.subheader("Setup Interview")
        col1, col2 = st.columns([2, 1])
        with col1:
            st.session_state.topic = st.text_input(
                "Enter Programming Language or Topic:", 
                "Python",
                help="E.g., Python, JavaScript, or Cloud Architecture."
            )
        with col2:
            st.write("") # Spacer
            if st.button("🚀 Start Interview", disabled=not st.session_state.topic):
                setup_interviewer_persona(st.session_state.topic)
                st.rerun()

    # --- Interview Chat Interface ---
    if st.session_state.chat is not None:
        
        # Display previous messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        st.markdown("---")
        
        # --- Video Input and Recording Controls ---
        st.subheader("🎤 Live Multimodal Input")
        
        # Enhanced WebRTC Configuration (for better connection stability)
        rtc_config = {
            "iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]
        }

        webrtc_ctx = webrtc_streamer(
            key="interview_video",
            video_processor_factory=VideoProcessor,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
            sendback_audio=False,
            rtc_configuration=rtc_config
        )
        
        if webrtc_ctx.video_processor:
            st.session_state.video_processor_instance = webrtc_ctx.video_processor
            
            is_recording = st.session_state.video_processor_instance.is_recording
            
            col_rec, col_stop = st.columns([1, 6])
            with col_rec:
                if not is_recording and col_rec.button("🔴 Start Recording Answer", key="btn_start_rec"):
                    st.session_state.video_processor_instance.is_recording = True
                    st.toast("Recording started! Speak your answer.", icon="🎥")
                elif is_recording and col_rec.button("⬛ Stop Recording", key="btn_stop_rec"):
                    st.session_state.video_processor_instance.is_recording = False
                    st.toast(f"Recording stopped. Captured {len(st.session_state.video_processor_instance.frames_to_analyze)} frames.", icon="✅")
                    
            st.info("💡 **Note:** Click 'Start Recording' when you begin your answer and 'Stop Recording' when you finish.")

        # --- Text/Transcribed Input ---
        user_input = st.chat_input("Type your answer here (or use the recording above):")

        if user_input:
            # 1. Record user message
            st.session_state.messages.append({"role": "user", "content": user_input})
            with st.chat_message("user"):
                st.markdown(user_input)

            # 2. Get AI response (Textual analysis + next question)
            # This call is now stable because the client is cached via @st.cache_resource
            response = st.session_state.chat.send_message(user_input)
            ai_response_text = response.text
            
            # --- Multimodal Analysis and Display ---
            full_ai_response = ai_response_text
            
            if st.session_state.video_processor_instance and st.session_state.video_processor_instance.frames_to_analyze:
                
                with st.spinner("🧠 Analyzing video frames for confidence..."):
                    visual_analysis_result = analyze_visual_confidence(
                        st.session_state.video_processor_instance.frames_to_analyze, 
                        user_input 
                    )
                
                # Combine visual analysis and the Gemini response
                full_ai_response = (
                    f"**Non-Verbal Assessment:**\n{visual_analysis_result}\n\n"
                    f"---\n\n**Interviewer Response (Textual Analysis & Next Question):**\n{ai_response_text}"
                )
                
                # Clear frames for the next turn
                st.session_state.video_processor_instance.frames_to_analyze = []
            
            # 4. Record and display AI message
            st.session_state.messages.append({"role": "assistant", "content": full_ai_response})
            with st.chat_message("assistant"):
                st.markdown(full_ai_response)
                
            # Stop recording state automatically if user typed an answer without stopping
            if st.session_state.video_processor_instance:
                 st.session_state.video_processor_instance.is_recording = False
            
            st.rerun()

if __name__ == "__main__":
    main()