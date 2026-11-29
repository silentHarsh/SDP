# Project Overview — AI Approach for Fashion Image Classification Using Neural Networks

> **Document Version:** 1.0  
> **Phase:** Phase 1 — Project Understanding and Planning  
> **Last Updated:** November 2026  

---

## 1. What Is Fashion Image Classification?

Fashion image classification is the task of **teaching a computer to look at an image of a clothing or accessory item and correctly identify what category it belongs to** — for example, recognising that a photo shows a "sneaker" rather than an "ankle boot".

This is a **supervised machine learning** task, meaning the model learns from thousands of labelled examples (images paired with their correct category names).

### Why Is This Hard for Computers?
Humans can instantly recognise a shirt vs a dress, but computers see images as grids of numbers (pixel values). There is no obvious rule linking raw pixel numbers to the concept of "shirt". Deep neural networks learn these mappings automatically from data.

---

## 2. Problem Statement

**The problem:** Manually tagging fashion products by category is time-consuming, error-prone and unscalable. E-commerce platforms handle millions of products daily.

**The solution:** Build an AI system that automatically classifies a fashion image into one of 10 categories with high accuracy.

**Research question:** Which neural network architecture — DNN (Deep Neural Network) or CNN (Convolutional Neural Network) — achieves higher classification accuracy on the Fashion-MNIST dataset, and what does the accuracy vs. complexity trade-off look like?

---

## 3. Why Is This Project Useful?

### Smart Retail
- Automated checkout systems can identify clothing items using cameras.
- Inventory management systems can sort and track products automatically.
- In-store recommendation systems can suggest similar items to shoppers.

### E-Commerce
- When a seller uploads a product image, the system can auto-fill the category.
- Search engines can find similar products by image rather than text.
- Recommendation engines show users items similar to what they are viewing.

### Academic Value
- Demonstrates complete machine learning pipeline from data to deployment.
- Covers core AIML concepts: image classification, neural networks, model evaluation.
- Provides hands-on experience with industry-standard tools.

---

## 4. How Neural Networks Solve This Problem

### Step 1 — The Network Sees Numbers
An image is a grid of pixels. A 28×28 grayscale image (Fashion-MNIST size) is a matrix of 784 numbers, each between 0 (black) and 255 (white).

### Step 2 — Layers Learn Features
A **Deep Neural Network (DNN)** passes these numbers through multiple layers of interconnected "neurons". Each layer learns to detect increasingly abstract patterns:
- Layer 1: edges and corners
- Layer 2: shapes (curves, rectangles)
- Layer 3: parts (sleeves, straps, soles)
- Final layer: category labels

### Step 3 — Convolutions Improve Accuracy
A **Convolutional Neural Network (CNN)** adds convolutional layers that scan the image with small filters, explicitly learning local spatial patterns (like "this arrangement of pixels looks like a sandal strap"). CNNs are especially effective for images.

### Step 4 — Training
The model makes predictions, compares them to the correct labels, measures the error (loss), and adjusts its internal weights to reduce the error. This process repeats thousands of times across many images.

### Step 5 — Prediction
Once trained, the model can take a new, unseen image and predict its category in milliseconds.

---

## 5. Why Fashion-MNIST Is Suitable

Fashion-MNIST was created by Zalando Research as a **drop-in replacement for the classic MNIST digit dataset**, specifically for benchmarking machine learning algorithms.

| Property | Detail |
|----------|--------|
| Total images | 70,000 |
| Training set | 60,000 images |
| Test set | 10,000 images |
| Image size | 28 × 28 pixels (grayscale) |
| Number of classes | 10 |
| File format | IDX binary (Keras loads it directly) |
| Source | Zalando product catalog |

### Why It Is Ideal for This Project
1. **Manageable size** — 70K images is enough to train a good model but not so large that it requires a supercomputer.
2. **Built into Keras** — `tf.keras.datasets.fashion_mnist.load_data()` downloads it in seconds.
3. **Well-balanced** — Each class has exactly 6,000 training and 1,000 test images.
4. **Harder than MNIST** — Provides a genuine challenge while still being approachable at student level.
5. **No preprocessing of raw photos** — Images are already resized and centred, letting the team focus on the neural network design.
6. **Industry-recognised benchmark** — Results can be compared to published research.

---

## 6. The 10 Fashion Classes

| Class ID | Label | Description |
|----------|-------|-------------|
| 0 | T-shirt/Top | Basic tops, t-shirts |
| 1 | Trouser | Pants and trousers |
| 2 | Pullover | Pullovers and sweaters |
| 3 | Dress | Dresses of all types |
| 4 | Coat | Coats and jackets |
| 5 | Sandal | Open-toed footwear |
| 6 | Shirt | Formal shirts |
| 7 | Sneaker | Sports shoes |
| 8 | Bag | Handbags, bags |
| 9 | Ankle Boot | Closed ankle footwear |

> **Note:** Classes 0 (T-shirt), 2 (Pullover), 4 (Coat) and 6 (Shirt) are visually similar — they represent the most challenging classification cases.

---

## 7. What the Final Application Will Do

The completed project will be a **Streamlit web application** where:

1. A user uploads an image of a fashion item (or selects a sample from the dataset).
2. The application runs the image through the trained neural network model.
3. The predicted category is displayed (e.g., "Sneaker — 94.3% confidence").
4. A bar chart shows the confidence scores for all 10 classes.
5. The team can demonstrate the model comparison (DNN vs CNN) performance metrics.

### Application Features (Phase 10 Target)
- Image upload and display
- Real-time prediction with confidence scores
- Visualisation of model confidence across all classes
- Model performance dashboard (accuracy, confusion matrix)
- Sample image gallery from the dataset

---

## 8. Expected Accuracy Targets

| Model | Expected Accuracy | Notes |
|-------|------------------|-------|
| Baseline (Logistic Regression) | ~84% | Reference point |
| DNN (3–5 hidden layers) | ~88–90% | Good student result |
| CNN (2–3 conv blocks) | ~91–93% | Strong student result |
| CNN + Optimisation | ~93–95% | Excellent result |

> These are realistic targets for Fashion-MNIST with this team's resources. State-of-the-art models achieve ~96%+ using advanced techniques not covered in this project.

---

## 9. Team Responsibilities

| Team Member | Primary Responsibilities |
|-------------|--------------------------|
| Harsh Kumawat (1DS25AI038) | Architecture design, Git/GitHub management, integration |
| Ayush Anjan Choudhary (1DS25AI018) | Model development (DNN & CNN), training pipeline |
| Kunal Kumar Singh (1DS25AI051) | Dataset handling, EDA, preprocessing pipeline |
| Krishna Arora (1DS25AI050) | Streamlit frontend, app development, final deployment |

> All team members are expected to contribute to documentation and testing.
