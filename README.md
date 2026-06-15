# 🤖 AI Photo Detector (MobileNetV2)

An interactive Computer Vision application built using **TensorFlow** and **Gradio**, deployed seamlessly on Hugging Face Spaces. 

This project demonstrates the power of **Transfer Learning** by utilizing **MobileNetV2**—a lightweight, state-of-the-art Deep Learning convolutional neural network (CNN). The model is pre-trained on the massive ImageNet dataset, allowing it to instantly recognize over 1,000 different everyday object classes (including cats, dogs, vehicles, household items, and more) with remarkable accuracy.

## 🌟 Key Features
* **Instant Classification:** Drag and drop or upload any common image format to analyze it in real time.
* **Top-3 Confidence Outputs:** Displays the top three most probable object matches complete with percentage confidence bars.
* **Optimized Architecture:** Uses a specialized CPU-friendly configuration for blazing-fast inference directly within cloud-hosted containers.
* **Clean UI:** Built with an intuitive, minimalist user interface using Gradio.

## 🛠️ Tech Stack & Concepts
* **Framework:** TensorFlow / Keras (Deep Learning & Computer Vision)
* **Model Backbone:** MobileNetV2 Architecture
* **Interface Layer:** Gradio
* **Hosting Platform:** Hugging Face Spaces (CPU Basic Infrastructure)

## 📁 How It Works Under the Hood
1. **Preprocessing:** The app accepts your uploaded image, standardizes its spatial size to $224 \times 224$ pixels, and converts it into a normalized tensor.
2. **Feature Extraction & Inference:** The matrix maps are passed through successive Convolutional, Pooling, and Dense layers within MobileNetV2.
3. **Softmax Output Decoding:** The final probabilities are filtered through a Softmax layer, decoded back into human-readable text labels, and mapped visually to the screen.

