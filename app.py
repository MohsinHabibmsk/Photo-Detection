import gradio as gr
import tensorflow as tf
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image

# 1. Load the pre-trained MobileNetV2 model
# This model is pre-trained on the ImageNet dataset and recognizes 1,000 objects
model = MobileNetV2(weights='imagenet')

def predict_image(img):
    """
    Takes an input image from Gradio, preprocesses it, 
    and returns predicted object labels with confidence scores.
    """
    if img is None:
        return "No image uploaded."
        
    # 2. Resize the image to 224x224 as required by MobileNetV2
    img_resized = tf.image.resize(img, (224, 224))
    
    # 3. Convert image to numpy array and add a batch dimension (1, 224, 224, 3)
    img_array = image.img_to_array(img_resized)
    img_array = np.expand_dims(img_array, axis=0)
    
    # 4. Preprocess the image (scales pixels to the format the model expects)
    img_preprocessed = preprocess_input(img_array)
    
    # 5. Run prediction
    predictions = model.predict(img_preprocessed)
    
    # 6. Decode the top 3 predictions into human-readable labels
    # Returns a list of tuples: (imagenet_id, label, probability)
    decoded_preds = decode_predictions(predictions, top=3)[0]
    
    # 7. Format the output for Gradio's Label component
    # e.g., {"label_name": confidence_float}
    result = {label.replace('_', ' ').title(): float(score) for _, label, score in decoded_preds}
    
    return result

# 8. Build the Gradio Interface
interface = gr.Interface(
    fn=predict_image,
    inputs=gr.Image(type="numpy", label="Upload an Image"),
    outputs=gr.Label(num_top_classes=3, label="Predictions"),
    title="🤖 AI Photo Detector",
    description="Upload a photo (Cat, Dog, Car, Bottle, etc.) to see what the MobileNetV2 deep learning model detects!",
    examples=["example_dog.jpg", "example_car.jpg"] # Optional: Add example images to your folder if desired
)

# 9. Launch the application
if __name__ == "__main__":
    interface.launch()