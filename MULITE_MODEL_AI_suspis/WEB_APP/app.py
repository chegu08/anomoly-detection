import os
import cv2
import json
import torch
import time
from threading import Timer
import torch.nn as nn
from flask import Flask, render_template, request, jsonify, url_for, redirect, flash, session, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from transformers import BartModel, BartTokenizer
from torchvision import models, transforms
from PIL import Image
from g4f.client import Client
from collections import Counter
from functools import wraps
from werkzeug.utils import secure_filename

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'your_secret_key_here'  # Replace with a secure key

# Configure SQLite database
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['OUTPUT_FOLDER'] = 'static/outputs'
app.config['TEMP_FOLDER'] = 'static/temp'
app.config['ALLOWED_EXTENSIONS'] = {'mp4', 'avi', 'mov', 'mkv', 'jpg', 'jpeg', 'png'}
db = SQLAlchemy(app)

# Create upload directories if they don't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)
os.makedirs(app.config['TEMP_FOLDER'], exist_ok=True)

# User model
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(128))
    full_name = db.Column(db.String(120))
    is_admin = db.Column(db.Boolean, default=False)

    def set_password(self, password):
        self.password_hash = generate_password_hash(password)

    def check_password(self, password):
        return check_password_hash(self.password_hash, password)

# Create tables
with app.app_context():
    db.create_all()

# Helper functions
def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

def cleanup_file(filepath, delay=3600):
    """Delete a file after delay seconds"""
    def remove_file():
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
        except Exception as e:
            app.logger.error(f"Error deleting file {filepath}: {str(e)}")
    Timer(delay, remove_file).start()

# Login required decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please log in to access this page.', 'danger')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

#########################################
# 1. Define the Model Architecture
#########################################
class MultiModalClassifier(nn.Module):
    def __init__(self, text_model, image_model, text_feat_dim, image_feat_dim, hidden_dim, num_classes):
        super(MultiModalClassifier, self).__init__()
        self.text_model = text_model
        self.image_model = image_model
        self.text_fc = nn.Linear(text_feat_dim, hidden_dim)
        self.image_fc = nn.Linear(image_feat_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)
    
    def forward(self, text_input=None, image_input=None):
        features = None
        if text_input is not None:
            text_input_filtered = {k: v for k, v in text_input.items() if k != "labels"}
            text_outputs = self.text_model(**text_input_filtered)
            pooled_text = text_outputs.last_hidden_state.mean(dim=1)
            text_features = self.text_fc(pooled_text)
            features = text_features if features is None else features + text_features
        if image_input is not None:
            image_features = self.image_model(image_input)
            image_features = self.image_fc(image_features)
            features = image_features if features is None else features + image_features
        if (text_input is not None) and (image_input is not None):
            features = features / 2
        logits = self.classifier(features)
        return logits

#########################################
# 2. Setup Device, Label Mapping & Load Encoders
#########################################
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
label_list = ["accident", "accident", "Fall-person", "fight", "fire", "suspicious_activity", "thief", "weapon"]
label2id = {label: idx for idx, label in enumerate(label_list)}
id2label = {idx: label for label, idx in label2id.items()}
num_classes = len(label_list)

model_name = "facebook/bart-base"
text_encoder = BartModel.from_pretrained(model_name).to(device)
text_feat_dim = text_encoder.config.d_model

image_encoder = models.resnet18(pretrained=True)
num_img_features = image_encoder.fc.in_features
image_encoder.fc = nn.Identity()
image_encoder.to(device)
image_feat_dim = num_img_features

hidden_dim = 512

#########################################
# 3. Instantiate and Load the Model
#########################################
model = MultiModalClassifier(
    text_model=text_encoder,
    image_model=image_encoder,
    text_feat_dim=text_feat_dim,
    image_feat_dim=image_feat_dim,
    hidden_dim=hidden_dim,
    num_classes=num_classes
).to(device)

MODEL_SAVE_PATH = "multimodal_model.pth"
model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
model.eval()

#########################################
# 4. Prepare Inference Functions
#########################################
image_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

tokenizer = BartTokenizer.from_pretrained(model_name)

def inference_text(model, tokenizer, text, device, max_length=128):
    encoding = tokenizer(text, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt")
    for key in encoding:
        encoding[key] = encoding[key].to(device)
    with torch.no_grad():
        logits = model(text_input=encoding, image_input=None)
    pred_id = torch.argmax(logits, dim=1).item()
    return id2label[pred_id]

def inference_image(model, image, transform, device):
    if isinstance(image, Image.Image):
        image = transform(image).unsqueeze(0).to(device)
    elif isinstance(image, torch.Tensor):
        image = image.unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(text_input=None, image_input=image)
    pred_id = torch.argmax(logits, dim=1).item()
    return id2label[pred_id]

def inference_both(model, tokenizer, text, image, transform, device, max_length=128):
    encoding = tokenizer(text, padding="max_length", truncation=True, max_length=max_length, return_tensors="pt")
    for key in encoding:
        encoding[key] = encoding[key].to(device)
    if isinstance(image, Image.Image):
        image = transform(image).unsqueeze(0).to(device)
    elif isinstance(image, torch.Tensor):
        image = image.unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(text_input=encoding, image_input=image)
    pred_id = torch.argmax(logits, dim=1).item()
    return id2label[pred_id]

def inference_video(model, video_path, transform, device, output_video_path):
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Could not open video file {video_path}")
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Use appropriate fourcc codec based on output extension
        ext = os.path.splitext(output_video_path)[1].lower()
        if ext == '.mp4':
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # or (*'avc1') for better compatibility
        elif ext == '.avi':
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
        else:
            raise ValueError(f"Unsupported video format {ext}")
        
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        if not out.isOpened():
            raise ValueError("Could not create output video")
        
        predictions = []
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            try:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_pil = Image.fromarray(frame_rgb)
                pred = inference_image(model, frame_pil, transform, device)
                predictions.append(pred)
                
                # Add prediction text to frame
                cv2.putText(frame, f"Pred: {pred}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                out.write(frame)
            except Exception as e:
                app.logger.error(f"Error processing frame: {str(e)}")
                continue
                
        cap.release()
        out.release()
        
        if not predictions:
            raise ValueError("No frames processed successfully")
            
        most_common = Counter(predictions).most_common(1)[0][0]
        return most_common, predictions
        
    except Exception as e:
        app.logger.error(f"Video processing error: {str(e)}")
        raise

def generate_report(pred_text, pred_image, pred_both, pred_video, video_frame_preds, sample_text, video_url):
    client = Client()
    report_prompt = f"""
    Generate a concise AI report summarizing the following detection results from a multimodal classifier:
    - Text-only prediction: {pred_text}
    - Image-only prediction: {pred_image}
    - Combined modalities (text+image) prediction: {pred_both}
    - Video-only prediction: {pred_video} (based on sampled frames: {video_frame_preds})
    The input text was: "{sample_text}"
    The input video was analyzed and the processed video is available at: {video_url}
    Provide a brief analysis of the consistency of the predictions across all modalities and a conclusion.
    """
    response = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": report_prompt}],
        web_search=False
    )
    return response.choices[0].message.content

#########################################
# 5. Define Routes for the Flask App
#########################################
@app.route('/')
def home():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return render_template('home.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        full_name = request.form.get('full_name', '')
        
        # Check if username or email already exists
        if User.query.filter_by(username=username).first():
            flash('Username already taken', 'danger')
            return redirect(url_for('register'))
        if User.query.filter_by(email=email).first():
            flash('Email already registered', 'danger')
            return redirect(url_for('register'))
        
        # Create new user
        new_user = User(username=username, email=email, full_name=full_name)
        new_user.set_password(password)
        
        # First user is admin
        if User.query.count() == 0:
            new_user.is_admin = True
        
        db.session.add(new_user)
        db.session.commit()
        
        flash('Registration successful! Please log in.', 'success')
        return redirect(url_for('login'))
    
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            session['user_id'] = user.id
            session['username'] = user.username
            session['is_admin'] = user.is_admin
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'danger')
            return redirect(url_for('login'))
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    session.clear()
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))

@app.route('/dashboard')
@login_required
def dashboard():
    user = User.query.get(session['user_id'])
    return render_template('dashboard.html', user=user)

@app.route('/analyze', methods=['GET', 'POST'])
@login_required
def analyze():
    if request.method == 'POST':
        # Get text input
        sample_text = request.form.get('text_input', '')
        
        # Process image file if provided
        image = None
        image_url = None
        if 'image_input' in request.files and request.files['image_input'].filename != '':
            image_file = request.files['image_input']
            if image_file and allowed_file(image_file.filename):
                try:
                    filename = secure_filename(f"img_{int(time.time())}_{image_file.filename}")
                    image_path = os.path.join(app.config['TEMP_FOLDER'], filename)
                    image_file.save(image_path)
                    image = Image.open(image_path).convert("RGB")
                    image_url = f"temp/{filename}"
                    cleanup_file(image_path)
                except Exception as e:
                    app.logger.error(f"Image processing error: {str(e)}")
                    flash(f"Image processing error: {str(e)}", 'danger')
        
        # Process video file if provided
        video_url = None
        original_video_url = None
        pred_video = "N/A"
        video_frame_preds = []
        
        if 'video_input' in request.files and request.files['video_input'].filename != '':
            video_file = request.files['video_input']
            if video_file and allowed_file(video_file.filename):
                try:
                    timestamp = int(time.time())
                    original_filename = secure_filename(f"upload_{timestamp}_{video_file.filename}")
                    output_filename = secure_filename(f"processed_{timestamp}_{os.path.splitext(video_file.filename)[0]}.mp4")
                    
                    original_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
                    output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
                    
                    video_file.save(original_path)
                    
                    # Process video
                    pred_video, video_frame_preds = inference_video(
                        model, original_path, image_transform, device, output_path
                    )
                    
                    # Generate URLs
                    original_video_url = f"uploads/{original_filename}"
                    video_url = f"outputs/{output_filename}"
                    
                    # Schedule cleanup
                    cleanup_file(original_path)
                    cleanup_file(output_path)
                    
                except Exception as e:
                    app.logger.error(f"Video processing error: {str(e)}")
                    flash(f"Video processing error: {str(e)}", 'danger')
        
        try:
            # Run inferences
            pred_text = inference_text(model, tokenizer, sample_text, device) if sample_text else "N/A"
            pred_image = inference_image(model, image, image_transform, device) if image is not None else "N/A"
            pred_both = inference_both(model, tokenizer, sample_text, image, image_transform, device) if (sample_text and image is not None) else "N/A"
            
            # Generate AI report
            ai_report = generate_report(
                pred_text, pred_image, pred_both, pred_video, 
                video_frame_preds, sample_text, 
                url_for('static', filename=video_url) if video_url else "N/A"
            )
            
            # AJAX response
            if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
                return jsonify({
                    "pred_text": pred_text,
                    "pred_image": pred_image,
                    "pred_both": pred_both,
                    "pred_video": pred_video,
                    "video_frame_preds": video_frame_preds,
                    "ai_report": ai_report,
                    "video_url": video_url,
                    "original_video_url": original_video_url,
                    "image_url": image_url
                })
            
            # Regular form submission response
            return render_template("analyze.html",
                                pred_text=pred_text,
                                pred_image=pred_image,
                                pred_both=pred_both,
                                pred_video=pred_video,
                                video_frame_preds=video_frame_preds,
                                ai_report=ai_report,
                                video_url=video_url,
                                original_video_url=original_video_url,
                                image_url=image_url,
                                sample_text=sample_text)
        
        except Exception as e:
            error_msg = f"Analysis error: {str(e)}"
            app.logger.error(error_msg)
            if request.headers.get('X-Requested-With') == 'XMLHttpRequest':
                return jsonify({"error": error_msg}), 500
            flash(error_msg, 'danger')
            return redirect(url_for('analyze'))
    
    # GET request - show empty form
    return render_template("analyze.html")

@app.route('/admin')
@login_required
def admin():
    if not session.get('is_admin'):
        flash('You do not have permission to access this page', 'danger')
        return redirect(url_for('dashboard'))
    
    users = User.query.all()
    return render_template('admin.html', users=users)

if __name__ == '__main__':
    app.run(debug=True)