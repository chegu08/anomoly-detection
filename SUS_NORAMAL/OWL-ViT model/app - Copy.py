import torch
from transformers import OwlViTProcessor, OwlViTForObjectDetection
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import gradio as gr

# Load the processor and model once
processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")
MODEL_NAME = "OWL-ViT"  # Define the model name

def detect_gun(image):
    """
    Detect guns in the uploaded image and draw bounding boxes with labels outside.
    Input: Gradio image (numpy array)
    Output: Processed image with bounding boxes (PIL Image), status text with model name
    """
    # Convert numpy array from Gradio to PIL Image
    image = Image.fromarray(image).convert("RGB")
    
    # Define the text query
    texts = [["gun", "firearm", "pistol", "rifle"]]
    
    # Process the inputs
    inputs = processor(text=texts, images=image, return_tensors="pt")
    
    # Get predictions
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Post-process the outputs
    target_sizes = torch.tensor([image.size[::-1]])
    results = processor.post_process_object_detection(
        outputs=outputs,
        target_sizes=target_sizes,
        threshold=0.1
    )[0]
    
    # Draw bounding boxes and labels
    draw = ImageDraw.Draw(image)
    detected = False
    
    # Load a larger font
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
    
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        if score > 0.1:  # Confidence threshold
            box = [int(i) for i in box.tolist()]
            # Draw the bounding box
            draw.rectangle(box, outline="red", width=3)
            
            # Calculate label position (above the box)
            label_text = f"Gun: {score:.2f}"
            text_bbox = draw.textbbox((0, 0), label_text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]
            
            # Position the label above the box, centered horizontally
            text_x = box[0] + (box[2] - box[0] - text_width) // 2
            text_y = box[1] - text_height - 5
            
            # Ensure the label doesn't go off the top of the image
            if text_y < 0:
                text_y = box[1] + 5
            
            # Draw the label
            draw.text((text_x, text_y), label_text, fill="red", font=font)
            detected = True
    
    # Return the processed image and detection status with model name
    status = f"Gun detected! (Detected by {MODEL_NAME})" if detected else f"No gun detected. (Processed by {MODEL_NAME})"
    return image, status

# Define the Gradio interface
interface = gr.Interface(
    fn=detect_gun,
    inputs=gr.Image(type="numpy", label="Upload an Image"),
    outputs=[
        gr.Image(type="pil", label="Result"),
        gr.Textbox(label="Detection Status")
    ],
    title="Gun Detection with OWL-ViT",
    description="Upload an image to detect guns. Red bounding boxes with labels will appear around detected guns. The model used for detection will be displayed below."
)

# Launch the interface
if __name__ == "__main__":
    interface.launch()