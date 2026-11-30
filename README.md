# Image Classification with a CNN on CIFAR-10

Ironhack AI Engineering bootcamp, Project 1, by Joemar (Geri) Netz.

I trained my own convolutional neural network (CNN) and a VGG16 transfer learning model to recognise 10 kinds of objects in small colour pictures. I also built a small web app where you can upload a picture and see what the model recognises.

## Results

| Model | Test accuracy | Macro F1 | Weights | Training time* |
|---|---|---|---|---|
| **My own CNN** (3 VGG-style blocks, batch normalization, dropout, data augmentation) | **88.53 %** | **0.884** | 552,874 | about 38 min |
| VGG16 transfer learning (ImageNet weights, fine-tuned) | 87.45 % | 0.874 | 14,848,586 | about 1 h 50 min |

*On a MacBook Air M5, CPU only.

My own CNN is my best model: slightly more accurate, 27 times smaller and about 3 times faster to train. Cat and dog are the hardest classes for both models.

## Dataset

CIFAR-10: 60,000 colour pictures of 32 x 32 pixels in 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck), 50,000 for training and 10,000 for testing. Keras downloads it automatically the first time (about 170 MB).

## Files

| File | What it does |
|---|---|
| `project_tools.py` | Class names, loading CIFAR-10 and preparing the pictures (used by all steps) |
| `step1_explore_data.py` | Counts the pictures per class and saves an example grid |
| `step2_train_model.py` | Builds and trains my CNN, saves the model and the training curves |
| `step3_evaluation_model.py` | Tests my CNN: accuracy, precision, recall, F1, confusion matrix, wrong guesses |
| `step4_transfer_learning_vgg16.py` | Transfer learning with VGG16 in two rounds (frozen, then fine-tuned) |
| `step5_evaluation_vgg16.py` | Tests the VGG16 model the same way as step 3 |
| `make_test_pictures.py` | Saves one test picture per class into `test_pictures/` for the app |
| `app.py` | The Streamlit web app |
| `models/` | The trained models (`cnn_cifar10.keras`, `vgg16_cifar10.keras`) |
| `figures/` | All charts and the classification reports |
| `test_pictures/` | 10 test pictures the models never saw during training |

## Installation

Tested with Python 3.12.

```bash
git clone https://github.com/GeriNetz-hub/project-1-deep-learning-image-classification-with-cnn.git
cd project-1-deep-learning-image-classification-with-cnn
conda create -n ironhack python=3.12
conda activate ironhack
pip install -r requirements.txt
```

## How to run

Run the steps in order from the project folder. A step that shows a chart waits until you close the chart window.

```bash
python step1_explore_data.py
python step2_train_model.py
python step3_evaluation_model.py
python step4_transfer_learning_vgg16.py
python step5_evaluation_vgg16.py
```

The trained models are already in `models/`, so you can skip the long training steps 2 and 4 and go straight to steps 3 and 5. Step 4 downloads the VGG16 ImageNet weights the first time (about 58 MB). On a Mac you can keep the computer awake during long training with `caffeinate -i python step4_transfer_learning_vgg16.py`.

## The web app

```bash
python -m streamlit run app.py
```

The app opens at http://localhost:8501. Upload one or more pictures (for example from `test_pictures/`), and the app shows which class my CNN recognises, with the probability for all 10 classes. It runs only on your own computer. Stop it with Control + C in the terminal.

## Report and presentation

- `report.pdf`: approach, results and analysis
- `presentation.pptx`: the slides for the class presentation
