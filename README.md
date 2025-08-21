# MNIST Handwritten Digit Classification

This project implements a neural network using PyTorch to classify handwritten digits from the MNIST dataset. The model is a simple feedforward neural network with a flatten layer, linear layers, and ReLU activations, trained on the MNIST dataset to recognize digits from 0 to 9.

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Code Explanation](#code-explanation)
- [Results](#results)
- [File Structure](#file-structure)
- [Requirements](#requirements)
- [Future Improvements](#future-improvements)

## Project Overview
The goal of this project is to build and train a neural network to classify handwritten digits (0–9) from the MNIST dataset using PyTorch. The project includes data loading, preprocessing, model training, evaluation, and visualization of predictions. A baseline model (`MNISTModelV0`) is implemented, achieving classification by flattening the 28x28 pixel images and passing them through fully connected layers.

## Dataset
The MNIST dataset is used, which consists of 70,000 grayscale images of handwritten digits (28x28 pixels):
- **Training set**: 60,000 images
- **Test set**: 10,000 images
- **Classes**: 10 (digits 0–9)

The dataset is automatically downloaded using `torchvision.datasets.MNIST` and transformed into tensors using `ToTensor()`.

## Model Architecture
The model (`MNISTModelV0`) is a simple feedforward neural network:
- **Input Layer**: Flattens the 28x28 images into a 784-dimensional vector (28 * 28).
- **Hidden Layer**: Linear layer with 10 hidden units and ReLU activation.
- **Output Layer**: Linear layer mapping to 10 classes (digits 0–9) with ReLU activation.
- **Loss Function**: Cross-Entropy Loss (`nn.CrossEntropyLoss`).
- **Optimizer**: Stochastic Gradient Descent (SGD) with a learning rate of 0.1.
- **Device**: Automatically uses GPU (`cuda`) if available, otherwise CPU.

The model is trained for 4 epochs with a batch size of 32.

## Installation
1. **Clone the Repository**:
   ```bash
   git clone https://github.com/anwarbarix427/mnist_classification.git
   cd mnist_classification
**Set Up a Virtual Environment (optional but recommended):**
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

**Set Up a Virtual Environment**
pip install -r requirements.txt
Install Dependencies:

**Install the required Python packages:**
python mnist_classification.py
Below is a detailed `README.md` file for your MNIST classification project. It provides an overview of the project, setup instructions, code explanation, usage, and additional details to make it clear and professional. The file is structured to be informative for users or collaborators who want to understand or run your project.

```markdown
# MNIST Handwritten Digit Classification

This project implements a neural network using PyTorch to classify handwritten digits from the MNIST dataset. The model is a simple feedforward neural network with a flatten layer, linear layers, and ReLU activations, trained on the MNIST dataset to recognize digits from 0 to 9.

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Code Explanation](#code-explanation)
- [Results](#results)
- [File Structure](#file-structure)
- [Requirements](#requirements)
- [Future Improvements](#future-improvements)
- [Contributing](#contributing)
- [License](#license)

## Project Overview
The goal of this project is to build and train a neural network to classify handwritten digits (0–9) from the MNIST dataset using PyTorch. The project includes data loading, preprocessing, model training, evaluation, and visualization of predictions. A baseline model (`MNISTModelV0`) is implemented, achieving classification by flattening the 28x28 pixel images and passing them through fully connected layers.

## Dataset
The MNIST dataset is used, which consists of 70,000 grayscale images of handwritten digits (28x28 pixels):
- **Training set**: 60,000 images
- **Test set**: 10,000 images
- **Classes**: 10 (digits 0–9)

The dataset is automatically downloaded using `torchvision.datasets.MNIST` and transformed into tensors using `ToTensor()`.

## Model Architecture
The model (`MNISTModelV0`) is a simple feedforward neural network:
- **Input Layer**: Flattens the 28x28 images into a 784-dimensional vector (28 * 28).
- **Hidden Layer**: Linear layer with 10 hidden units and ReLU activation.
- **Output Layer**: Linear layer mapping to 10 classes (digits 0–9) with ReLU activation.
- **Loss Function**: Cross-Entropy Loss (`nn.CrossEntropyLoss`).
- **Optimizer**: Stochastic Gradient Descent (SGD) with a learning rate of 0.1.
- **Device**: Automatically uses GPU (`cuda`) if available, otherwise CPU.

The model is trained for 4 epochs with a batch size of 32.

## Installation
1. **Clone the Repository**:
   ```bash
   git clone https://github.com/anwarbarix427/mnist_classification.git
   cd mnist_classification
   ```

2. **Set Up a Virtual Environment** (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Dependencies**:
   Install the required Python packages:
   ```bash
   pip install -r requirements.txt
   ```

4. **Download the MNIST Dataset**:
   The dataset is automatically downloaded when the script runs, stored in the `data/` directory.

## Usage
1. **Run the Script**:
   Ensure you're in the project directory and execute the main script:
   ```bash
   python mnist_classification.py
   ```
   This will:
   - Load and preprocess the MNIST dataset.
   - Train the model for 4 epochs.
   - Evaluate the model on the test set.
   - Display predictions for 9 random test samples with a visualization.

2. **Output**:
   - Training and test loss/accuracy metrics.
   - A plot of 9 test images with predicted and true labels (green for correct, red for incorrect).

## Code Explanation
The script (`mnist_classification.py`) performs the following steps:
1. **Data Loading**:
   - Loads the MNIST dataset using `torchvision.datasets.MNIST`.
   - Converts images to tensors with `ToTensor()`.
   - Creates `DataLoader` objects for batching (batch size = 32).

2. **Data Visualization**:
   - Displays a single image and a 4x4 grid of 16 training samples using `matplotlib`.

3. **Model Definition**:
   - Defines `MNISTModelV0`, a subclass of `nn.Module`, with a flatten layer, two linear layers, and ReLU activations.
   - Moves the model to GPU if available.

4. **Training Loop**:
   - Trains the model for 4 epochs using SGD and Cross-Entropy Loss.
   - Logs loss every 500 batches and computes average training loss.

5. **Testing**:
   - Evaluates the model on the test set, calculating average test loss and accuracy.
   - Uses a custom `accuracy_fn` from `helper_functions` for accuracy computation.

6. **Prediction and Visualization**:
   - Makes predictions on 9 random test samples using a custom `make_predictions` function.
   - Plots predictions with true labels, coloring titles green (correct) or red (incorrect).

7. **Evaluation**:
   - Uses a custom `eval_model` function to return model name, test loss, and test accuracy.

## Results
After training for 4 epochs:
- **Average Training Loss**: Varies (e.g., ~0.3–0.5, depending on run).
- **Average Test Loss**: Varies (e.g., ~0.3–0.5).
- **Test Accuracy**: Typically ~80–90% (exact value depends on run).

The model performs reasonably well for a baseline but could be improved (see [Future Improvements](#future-improvements)).

Example output:
```
Epoch: 0
-------
locked at 0/60000 training samples, loss: 2.30187
locked at 16000/60000 training samples, loss: 0.45678
...
Average training loss: 0.41234
Average test loss: 0.39876
Test accuracy: 0.87500
Model 0 results: {'model_name': 'MNISTModelV0', 'model_loss': 0.39876, 'model_acc': 0.87500}
```

A plot of 9 test samples shows predicted vs. true labels.

## File Structure
```
mnist_classification/
├── data/                    # MNIST dataset (auto-downloaded)
├── mnist_classification.py  # Main script with model training and evaluation
├── helper_functions.py      # Contains accuracy_fn (not included in repo)
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

## Requirements
The project requires the following Python packages (listed in `requirements.txt`):
```
torch==2.0.1
torchvision==0.15.2
matplotlib==3.7.1
tqdm==4.65.0
```

Install them using:
```bash
pip install torch torchvision matplotlib tqdm
```

**Note**: The script assumes a `helper_functions.py` file with an `accuracy_fn` function. If this file is missing, you need to define the
