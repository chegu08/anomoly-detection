import torch
import torch.nn as nn
from torchvision import models, transforms
import cv2
import numpy as np
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from datetime import datetime
import os
import tempfile
import gradio as gr
from PIL import Image
import time

# -----------------------
# Global configurations
# -----------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class_names = ['Fall-person', 'accident', 'breaking', 'fight', 'fire',
               'suspicious_activity', 'thief', 'weapon']
num_classes = len(class_names)

data_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

SMTP_SERVER = 'smtp.gmail.com'
SMTP_PORT = 587
EMAIL_FROM = 'daminmain@gmail.com'
EMAIL_PASSWORD = 'kpqtxqskedcykwjz'
EMAIL_TO = 'bashith67@gmail.com'

CONFIDENCE_THRESHOLD = 70.0
ALERT_COOLDOWN = 300
frame_skip = 1
last_alert_time = 0

# -----------------------
# Helper Functions
# -----------------------

def send_email_alert(pred_class, confidence, timestamp, source="Video"):
    global last_alert_time
    current_time = time.time()
    if current_time - last_alert_time < ALERT_COOLDOWN:
        return

    msg = MIMEMultipart()
    msg['From'] = EMAIL_FROM
    msg['To'] = EMAIL_TO
    msg['Subject'] = f"Alert: Suspicious Activity Detected - {pred_class} ({source})"

    body = f"""
    Suspicious activity detected!
    Source: {source}
    Class: {pred_class}
    Confidence: {confidence:.2f}%
    Timestamp: {timestamp}
    Please take appropriate action.
    """
    msg.attach(MIMEText(body, 'plain'))

    try:
        server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
        server.starttls()
        server.login(EMAIL_FROM, EMAIL_PASSWORD)
        server.send_message(msg)
        server.quit()
        print(f"Email alert sent for {pred_class} at {timestamp} ({source})")
        last_alert_time = current_time
    except Exception as e:
        print(f"Failed to send email: {e}")

def load_model(model_path, num_classes):
    model = models.resnet50(weights=None)
    num_ftrs = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Linear(num_ftrs, 512),    # fc.0
        nn.ReLU(),                   # fc.1
        nn.Dropout(0.5),             # fc.2 (added to match saved model)
        nn.Linear(512, num_classes)  # fc.3
    )

    state_dict = torch.load(model_path, map_location=device)

    new_state_dict = {}
    for key, value in state_dict.items():
        new_key = key.replace("resnet.", "") if key.startswith("resnet.") else key
        new_state_dict[new_key] = value

    model.load_state_dict(new_state_dict)
    model = model.to(device)
    model.eval()
    return model

def predict_frame(frame, model):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_pil = Image.fromarray(frame_rgb)
    input_tensor = data_transforms(frame_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        _, pred = torch.max(outputs, 1)
        confidence = torch.softmax(outputs, dim=1)[0][pred].item() * 100

    return class_names[pred.item()], confidence

def annotate_frame(frame, pred_class, confidence):
    label = f"{pred_class}: {confidence:.2f}%"
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2, cv2.LINE_AA)
    return frame

# -----------------------
# Load Model
# -----------------------

model_path = 'resnet50_custom_1.pth'
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found: {model_path}")
model = load_model(model_path, num_classes)

# -----------------------
# Gradio Interface Functions
# -----------------------

def process_gradio_image(image):
    if image is None:
        return None, "No image provided."
    frame = np.array(image)
    frame = cv2.resize(frame, (640, 480))
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    pred_class, confidence = predict_frame(frame, model)
    annotated_frame = annotate_frame(frame.copy(), pred_class, confidence)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    if confidence >= CONFIDENCE_THRESHOLD:
        send_email_alert(pred_class, confidence, timestamp, "Image File")

    annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
    return annotated_frame, f"Prediction: {pred_class} with {confidence:.2f}% confidence at {timestamp}"

def process_gradio_video(video_file):
    if video_file is None:
        return None, "No video file provided."

    cap = cv2.VideoCapture(video_file, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        return None, "Error: Could not open video file."

    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    temp_video_path = os.path.join(tempfile.gettempdir(), "output_video.avi")
    out = cv2.VideoWriter(temp_video_path, cv2.VideoWriter_fourcc(*'XVID'), fps, (frame_width, frame_height))

    frame_count = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % (frame_skip + 1) == 0:
            pred_class, confidence = predict_frame(frame, model)
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            annotated_frame = annotate_frame(frame.copy(), pred_class, confidence)

            if confidence >= CONFIDENCE_THRESHOLD:
                send_email_alert(pred_class, confidence, timestamp, "Video File")

            out.write(annotated_frame)
        else:
            out.write(frame)
        frame_count += 1

    cap.release()
    out.release()
    return temp_video_path, "Video processed successfully."

def webcam_stream(state):
    if state is None:
        state = {"running": False, "cap": None}

    if not state["running"]:
        state["cap"] = cv2.VideoCapture(0)
        if not state["cap"].isOpened():
            return None, "Error: Could not access webcam.", state
        state["running"] = True

    cap = state["cap"]
    while state["running"]:
        ret, frame = cap.read()
        if not ret:
            cap.release()
            state["running"] = False
            state["cap"] = None
            yield None, "Error: Could not read frame from webcam.", state
            break

        frame = cv2.resize(frame, (640, 480))
        pred_class, confidence = predict_frame(frame, model)
        annotated_frame = annotate_frame(frame.copy(), pred_class, confidence)

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if confidence >= CONFIDENCE_THRESHOLD:
            send_email_alert(pred_class, confidence, timestamp, "Live Webcam")

        annotated_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        yield annotated_frame, f"Prediction: {pred_class} with {confidence:.2f}% confidence at {timestamp}", state
        time.sleep(0.1)

def start_webcam(state):
    if state is None or not state.get("running", False):
        gen = webcam_stream(state if state else {"running": False, "cap": None})
        return next(gen)
    return None, "Webcam already running.", state

def stop_webcam(state):
    if state is not None and state.get("running", False) and state["cap"] is not None:
        state["cap"].release()
        state["running"] = False
        state["cap"] = None
    return None, "Webcam stopped.", state

# -----------------------
# Gradio App Layout
# -----------------------

with gr.Blocks(title="Suspicious Activity Detection App") as demo:
    gr.Markdown("## Suspicious Activity Detection using Custom ResNet50 Model")

    with gr.Tabs():
        with gr.TabItem("Video File Detection"):
            gr.Markdown("Upload a video file to process and annotate suspicious activity detections.")
            video_input = gr.Video(label="Upload Video")
            video_output = gr.Video(label="Annotated Video")
            video_status = gr.Textbox(label="Status")
            video_btn = gr.Button("Process Video")
            video_btn.click(fn=process_gradio_video, inputs=video_input, outputs=[video_output, video_status])

        with gr.TabItem("Image Detection"):
            gr.Markdown("Upload an image file to process and annotate suspicious activity detections.")
            image_input = gr.Image(label="Upload Image", type="pil")
            image_output = gr.Image(label="Annotated Image")
            image_info = gr.Textbox(label="Prediction Info")
            image_btn = gr.Button("Process Image")
            image_btn.click(fn=process_gradio_image, inputs=image_input, outputs=[image_output, image_info])

        with gr.TabItem("Live Webcam Detection"):
            gr.Markdown("Real-time detection from your webcam. Start the webcam feed below.")
            state = gr.State()
            live_output = gr.Image(label="Live Feed")
            live_info = gr.Textbox(label="Prediction Info")
            with gr.Row():
                start_btn = gr.Button("Start Webcam")
                stop_btn = gr.Button("Stop Webcam")

            start_btn.click(fn=start_webcam, inputs=state, outputs=[live_output, live_info, state])
            stop_btn.click(fn=stop_webcam, inputs=state, outputs=[live_output, live_info, state])
            start_btn.click(fn=webcam_stream, inputs=state, outputs=[live_output, live_info, state])

    gr.Markdown("**Note:** Email alerts will be sent automatically if suspicious activity is detected with confidence above the threshold.")

demo.launch(share=True)
