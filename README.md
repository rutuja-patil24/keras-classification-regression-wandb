# Keras Classification & Regression with Weights & Biases

Three deep learning pipelines in TensorFlow/Keras, covering the three core problem types: **text classification, regression, and image classification**. Each run is tracked in **Weights & Biases (W&B)** and evaluated with standard metrics and plots.

| Task | Dataset | Model | Result |
|---|---|---|---|
| Sentiment classification | IMDB movie reviews | Bidirectional LSTM | **80.2%** test accuracy |
| Regression | California housing prices | Dense neural network | **R² 0.79**, MAE 0.35 (≈ $35k) |
| Image classification | CIFAR-10 | CNN (Keras Functional API) | **72.6%** test accuracy |

**Tech:** Python · TensorFlow / Keras · Weights & Biases · scikit-learn · Matplotlib · Seaborn · Google Colab

---

## 1. IMDB sentiment classification

Notebook: [`01_IMDB_Sentiment_Classification.ipynb`](01_IMDB_Sentiment_Classification.ipynb) · [Open in Colab](https://colab.research.google.com/drive/12pApX8IZqEO_ikp2SDwEflxHrDaN-IxU?usp=sharing) · [W&B project](https://wandb.ai/rutujabhaskarrao-patil-san-jose-state-university/imdb-sentiment-classification)

Classifies movie reviews as positive or negative.

- **Model:** embedding layer → two stacked bidirectional LSTMs (64 and 32 units) → dense layer → sigmoid output
- **Training:** 5 epochs, reviews padded to a fixed length
- **Evaluation:** confusion matrix, ROC curve, precision-recall curve, training history
- **Result:** 80.2% accuracy on the test set

## 2. California housing price regression

Notebook: [`02_California_Housing_Regression.ipynb`](02_California_Housing_Regression.ipynb) · [Open in Colab](https://colab.research.google.com/drive/1B7CabEMxe9hRoHr4R6Zx1VGnVbeukzns?usp=sharing) · [W&B project](https://wandb.ai/rutujabhaskarrao-patil-san-jose-state-university/california-housing-regression)

Predicts the median house value of a California district from features such as income, house age and population.

- **Model:** dense layers (128 → 64 → 32) with dropout, single linear output
- **Training:** 50 epochs
- **Evaluation:** loss curves, actual-vs-predicted plot, residual distribution
- **Result:** R² 0.79, MAE 0.35, RMSE 0.52 (target in units of $100k)

![Actual vs predicted median house value](images/housing-actual-vs-predicted.png)

## 3. CIFAR-10 image classification

Notebook: [`03_Image_Classification_CIFAR_10.ipynb`](03_Image_Classification_CIFAR_10.ipynb) · [Open in Colab](https://colab.research.google.com/drive/1mkiI1amPvfsA8oZGeVGeWgHoZF5MscML?usp=sharing) · [W&B project](https://wandb.ai/rutujabhaskarrao-patil-san-jose-state-university/cifar10-image-classification)

Classifies 32×32 images into 10 categories (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck).

- **Model:** three convolution + pooling blocks (32 → 64 → 128 filters) → dense layer with dropout → softmax output, built with the Keras Functional API
- **Training:** 10 epochs
- **Evaluation:** confusion matrix, per-class ROC and precision-recall curves, sample predictions, training history
- **Result:** 72.6% test accuracy. The confusion matrix shows the model's main mix-ups: cats vs. dogs and automobiles vs. trucks.

![CIFAR-10 confusion matrix](images/cifar10-confusion-matrix.png)

![CIFAR-10 accuracy and loss over epochs](images/cifar10-training-curves.png)

---

## Running the notebooks

Open a notebook in Google Colab and run all cells. A GPU runtime speeds up the LSTM and CNN (**Runtime → Change runtime type**). Logging to W&B asks for your own W&B API key when the notebook starts.

Completed for CMPE 258 (Deep Learning), MS Software Engineering, San José State University (Spring 2025).
