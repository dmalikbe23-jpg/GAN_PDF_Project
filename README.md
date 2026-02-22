# Learning Probability Density Function using GAN

## 📌 Project Overview

This project learns an unknown Probability Density Function (PDF) from data using a Generative Adversarial Network (GAN).

The dataset contains air quality measurements from India.  
We use the NO₂ concentration (`no2` column) as the feature.

The goal is to model the probability density of a transformed random variable without assuming any analytical distribution.

---

## 🎯 Objective

We transform the original feature x (NO₂ concentration) into a new variable z using:

z = x + a_r * sin(b_r * x)

where:

- a_r = 0.5 * (r % 7)
- b_r = 0.3 * ((r % 5) + 1)
- r = University Roll Number

No analytical PDF is provided.

The GAN must learn the distribution only from samples of z.

---

## 📂 Dataset

Dataset: India Air Quality Data  
Source: Kaggle  

Column used:
- no2

---

## 🔄 Data Preprocessing

1. Loaded CSV file using encoding="latin1"
2. Replaced "NA" values with NaN
3. Converted data to numeric
4. Removed missing values
5. Applied transformation to compute z
6. Normalized z for stable GAN training

---

## 🧠 GAN Architecture

### Generator
- Input: 10-dimensional random noise vector
- Hidden Layer 1: 64 neurons (ReLU)
- Hidden Layer 2: 64 neurons (ReLU)
- Output: 1 value (generated z)

### Discriminator
- Input: 1 value
- Hidden Layer 1: 64 neurons (ReLU)
- Hidden Layer 2: 64 neurons (ReLU)
- Output: Probability (Real or Fake)

Loss Function:
- Binary Cross Entropy (BCELoss)

Optimizer:
- Adam
- Learning rate = 0.0005

Training:
- 3000 epochs
- Batch size = 128

---

## 📊 PDF Estimation

After training the GAN:

1. Generate 15,000 samples from the Generator
2. Use Kernel Density Estimation (KDE) to approximate the PDF
3. Compare:
   - Histogram of real transformed data
   - GAN estimated density curve

---

## 📈 Results

The GAN successfully:

- Learned the major modes of the distribution
- Approximated the transformed data distribution
- Produced smooth density estimation using KDE

---

## 🔍 Observations

### Mode Coverage
The GAN captured the main peaks of the distribution effectively.

### Training Stability
Initial oscillations were observed (normal in GAN training), but the model stabilized after sufficient epochs.

### Quality of Generated Distribution
The generated samples closely follow the real transformed distribution. KDE provides smooth density estimation.

---

## 🛠 How to Run the Project

1. Install required libraries:

pip install torch pandas numpy matplotlib scikit-learn

2. Place `data.csv` in the project folder.

3. Run the script:

python gan_pdf.py

---

## 📌 Project Files

- gan_pdf.py
- data.csv
- README.md

---

## 👩‍💻 Author

Name: Disha Malik 
Roll Number: 102303141 
Course: Probability & Statistics  

---

## 🚀 Conclusion

This project demonstrates how Generative Adversarial Networks (GANs) can learn an unknown probability density function directly from data samples without assuming any parametric distribution.

It highlights the effectiveness of generative models in statistical learning and density estimation.