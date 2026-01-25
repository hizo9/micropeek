# Imports
import gradio as gr
import cv2
import numpy as np
from ultralytics import YOLO
from groq import Groq
import os
import uuid
from datetime import datetime
from dotenv import load_dotenv
from fpdf import FPDF

# Configs
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")
client = Groq(api_key=api_key) if api_key else None

MODEL_ID = "llama-3.3-70b-versatile"
MODEL_PATH = "best.pt" if os.path.exists("best.pt") else "models/best.pt"
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model file 'best.pt' not found. Please place it in 'models/best.pt' or the project root.")
yolo_model = YOLO(MODEL_PATH)

LOGO_PATH = "logo.png"

# Codes
def detect_microbes(image, conf_threshold):
    if image is None:
        return None, "⚠️ Please upload a slide.", "none", ""

    img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    results = yolo_model(img, conf=conf_threshold, verbose=False)

    detections = [yolo_model.names[int(box.cls)] for box in results[0].boxes]
    context = ", ".join(detections) if detections else "no microorganisms detected"

    annotated = cv2.cvtColor(results[0].plot(), cv2.COLOR_BGR2RGB)

    trigger_text = f"I have detected: {context}. Can you explain what these are?"
    return annotated, f"Specimens Found: {len(detections)}", context, trigger_text

def chat_logic(message, history, context):
    if not client:
        return "⚠️ API Key not configured."

    system_prompt = (
        f"You are Micropeek AI, an expert digital microbiologist. "
        f"Your mission is to provide clear, scientific, and helpful analysis of microscopic specimens. "
        f"Context for this session: {context}. "
        f"Always be professional, precise, and refer to yourself as Micropeek AI if asked."
    )

    messages = [{"role": "system", "content": system_prompt}]

    trimmed_history = history[-5:] if len(history) > 5 else history
    for msg in trimmed_history:
        messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": message})

    try:
        completion = client.chat.completions.create(model=MODEL_ID, messages=messages)
        return completion.choices[0].message.content
    except Exception:
        return "⚠️ API Error."

def generate_report(status, context, history):
    pdf = FPDF()
    pdf.add_page()

    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, txt="Micropeek Analysis: Digital Transcript", ln=True, align='L')

    pdf.set_font("Arial", size=9)
    pdf.set_text_color(100, 100, 100)
    timestamp = datetime.now().strftime("%Y-%m-%d | %H:%M:%S")
    pdf.cell(0, 5, txt=f"Log Generated: {timestamp} | System Status: {status}", ln=True)
    pdf.ln(5)

    pdf.set_draw_color(180, 180, 180)
    pdf.line(10, pdf.get_y(), 200, pdf.get_y())
    pdf.ln(10)

    if history:
        for msg in history:
            is_user = msg['role'] == 'user'
            role_label = "[User]" if is_user else "[AI Chatbot]"
            content = msg['content']

            if isinstance(content, list):
                content = " ".join([item.get("text", "") if isinstance(item, dict) else str(item) for item in content])

            clean_content = content.replace('*', '').replace('_', '').replace('#', '')

            pdf.set_font("Arial", 'B', 10)
            if is_user:
                pdf.set_text_color(50, 50, 50)
            else:
                pdf.set_text_color(24, 0, 173)

            pdf.cell(0, 8, txt=role_label, ln=True)

            pdf.set_font("Arial", size=10)
            pdf.set_text_color(0, 0, 0)

            safe_text = str(clean_content).encode('latin-1', 'replace').decode('latin-1')
            pdf.multi_cell(0, 6, txt=safe_text)

            pdf.ln(4)
            pdf.set_draw_color(220, 220, 220)
            pdf.line(10, pdf.get_y(), 200, pdf.get_y())
            pdf.ln(6)
    else:
        pdf.set_font("Arial", 'I', 10)
        pdf.cell(0, 10, txt="No conversation turns found in this session.", ln=True)

    report_filename = f"report_{uuid.uuid4().hex[:8]}.pdf"
    pdf.output(report_filename)
    return report_filename

# Interface
branded_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;700;800&display=swap');
:root { --font: 'Inter', sans-serif !important; }
#header-container { display: flex !important; flex-direction: column !important; align-items: center !important; justify-content: center !important; width: 100% !important; margin-bottom: 20px !important; }
.logo-style { max-width: 300px !important; border: none !important; background: transparent !important; box-shadow: none !important; }
#subtitle-container p { text-align: center !important; color: #1e293b !important; font-weight: 700 !important; font-size: 1.1rem !important; margin-top: 10px !important; line-height: 1.2 !important; }
.primary-btn { background-color: #1800AD !important; color: white !important; font-weight: 800 !important; border-radius: 8px !important; height: 50px !important; }
.gradio-container { background-color: #ffffff !important; }
footer { display: none !important; }
"""

force_light_js = "function() { document.documentElement.classList.remove('dark'); document.documentElement.style.colorScheme = 'light'; }"

with gr.Blocks(title="Micropeek AI") as demo:
    detection_context = gr.State("no microorganisms detected")
    auto_trigger_msg = gr.State("")

    with gr.Column(elem_id="header-container"):
        if os.path.exists(LOGO_PATH):
            gr.Image(LOGO_PATH, show_label=False, container=False, interactive=False, buttons=[], elem_classes="logo-style", width=300)
        else:
            gr.Markdown("# Micropeek AI")
        gr.Markdown("Intelligence-Driven Microscopy & Specimen Analysis", elem_id="subtitle-container")

    with gr.Row(equal_height=True):
        with gr.Column(scale=2):
            with gr.Row():
                input_img = gr.Image(label="SLIDE UPLOAD", type="pil", height=350, sources=["upload", "clipboard"])
                output_img = gr.Image(label="ANALYSIS VIEW", interactive=False, height=350)

            conf_slider = gr.Slider(0.1, 0.9, 0.3, label="SENSITIVITY")

            with gr.Row():
                detect_btn = gr.Button("RUN ANALYSIS", variant="primary", elem_classes="primary-btn")

            status_box = gr.Textbox(label="SYSTEM STATUS", interactive=False)

            with gr.Column():
                report_btn = gr.Button("📄 GENERATE PDF REPORT", variant="secondary")
                file_output = gr.File(label="Download Latest Report", height=120)

        with gr.Column(scale=1):
            chatbot = gr.ChatInterface(fn=chat_logic, additional_inputs=[detection_context], fill_height=True)

    detect_btn.click(
        fn=detect_microbes,
        inputs=[input_img, conf_slider],
        outputs=[output_img, status_box, detection_context, auto_trigger_msg]
    ).then(
        fn=lambda x: x,
        inputs=[auto_trigger_msg],
        outputs=[chatbot.textbox]
    ).then(
        fn=None,
        js="() => document.querySelector('#chatbot textarea').dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', keyCode: 13, bubbles: true}))"
    )

    report_btn.click(
        fn=generate_report,
        inputs=[status_box, detection_context, chatbot.chatbot],
        outputs=[file_output]
    )

# app.py
if __name__ == "__main__":
    demo.launch(theme=gr.themes.Default(primary_hue="blue", neutral_hue="slate"), css=branded_css, js=force_light_js)