import torch
from PIL import Image
import requests
from transformers import OwlViTProcessor, OwlViTForObjectDetection
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import gradio as gr

# Load OWL-ViT model and processor
processor = OwlViTProcessor.from_pretrained("google/owlvit-base-patch32")
model = OwlViTForObjectDetection.from_pretrained("google/owlvit-base-patch32")

# Define the detection categories
dangerous_items = [
    "gun", "pistol", "rifle", "shotgun", "firearm", "weapon",
    "knife", "dagger", "sword", "blade",
    "thief", "robbery", "stealing", "burglary",
    "fire", "flame", "burning", "smoke",
    "fight", "brawl", "assault", "violence", "physical altercation",
    "accident", "car crash", "collision", "injury", "medical emergency"
]

def detect_dangerous_items(image_path):
    # Load and process the image
    image = Image.open(image_path).convert('RGB')
    
    # Process inputs
    inputs = processor(text=dangerous_items, images=image, return_tensors="pt")
    
    # Get predictions
    with torch.no_grad():
        outputs = model(**inputs)
    
    # Convert outputs to proper format (post-processing)
    target_sizes = torch.tensor([image.size[::-1]])
    results = processor.post_process_object_detection(outputs, threshold=0.1, target_sizes=target_sizes)[0]
    
    # Visualize the results
    plt.figure(figsize=(16, 10))
    plt.imshow(image)
    ax = plt.gca()
    
    detected_items = []
    
    for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
        box = [round(i, 2) for i in box.tolist()]
        category = dangerous_items[label]
        
        # Only show results with score > 0.3
        if score >= 0.3:
            detected_items.append({
                "category": category,
                "confidence": round(float(score), 3),
                "box": box
            })
            
            # Create a Rectangle patch
            x, y, width, height = box[0], box[1], box[2] - box[0], box[3] - box[1]
            rect = patches.Rectangle((x, y), width, height, linewidth=2, 
                                    edgecolor="red", facecolor="none")
            
            # Add the patch to the Axes
            ax.add_patch(rect)
            
            # Add text label with score
            plt.text(
                x, y - 10, 
                f"{category}: {round(float(score), 2)}", 
                color="white", 
                fontsize=12, 
                backgroundcolor="red"
            )
    
    plt.axis('off')
    
    # Save the output image with detections
    output_path = image_path.replace('.', '_detected.')
    plt.savefig(output_path, bbox_inches='tight')
    plt.close()
    
    return output_path, detected_items

def gradio_interface(image):
    output_path, detections = detect_dangerous_items(image.name)
    
    # Format detection results as text
    detection_text = ""
    if detections:
        detection_text = "Detected items:\n"
        for item in detections:
            detection_text += f"- {item['category']} (confidence: {item['confidence']})\n"
    else:
        detection_text = "No dangerous items detected"
    
    return Image.open(output_path), detection_text

# Create Gradio interface
interface = gr.Interface(
    fn=gradio_interface,
    inputs=gr.Image(type="filepath"),
    outputs=[
        gr.Image(type="pil", label="Detection Results"),
        gr.Textbox(label="Detections")
    ],
    title="Dangerous Object and Situation Detection",
    description="Upload an image to detect guns, knives, theft, fires, fights, and accidents using OWL-ViT"
)

# Test with a sample image if provided
def test_single_image(image_path):
    output_path, detections = detect_dangerous_items(image_path)
    print(f"Processed image saved to: {output_path}")
    print("Detections:")
    for detection in detections:
        print(f"- {detection['category']} (confidence: {detection['confidence']})")
    print(f"Total detected items: {len(detections)}")
    return output_path, detections

# Example usage:
# test_single_image("path/to/test_image.jpg")

# Launch the Gradio interface
if __name__ == "__main__":
    interface.launch()