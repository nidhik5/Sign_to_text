# Sign_to_text
# Sign Language Recognition Pipeline (ASL MNIST)
A complete end-to-end deep learning and MLOps pipeline for American Sign Language (ASL) recognition using the Sign MNIST dataset. This project combines data versioning, experiment tracking, hyperparameter tuning, and containerization to create a reproducible machine learning workflow.

---

## 🚀 Features
* Deep learning-based ASL gesture classification
* Data preprocessing and corruption pipeline
* DVC-based reproducible workflows
* MLflow experiment tracking and model logging
* Hyperparameter tuning with AutoML/Hyperband
* Dockerized environment for reproducibility
* Saved trained models and tuning artifacts

---

## 🧠 Dataset
This project uses the Sign MNIST dataset:
* 28x28 grayscale images
* 24 ASL alphabet classes
* CSV-based dataset format

Dataset files included:
* `sign_mnist_train.csv`
* `sign_mnist_test.csv`

---

## ⚙️ Installation
### Clone Repository
```bash
git clone <your-repository-url>
cd <repository-name>
```

### Create Virtual Environment
```bash
python -m venv venv
```

Activate environment:

#### Linux/macOS
```bash
source venv/bin/activate
```

#### Windows
```bash
venv\Scripts\activate
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🐳 Docker Usage
### Build Docker Image
```bash
docker build -t asl-recognition .
```

### Run Container
```bash
docker run -it --rm asl-recognition
```

---

## 📊 MLflow Tracking
Start MLflow UI:
```bash
mlflow ui
```

Open in browser:
```text
http://127.0.0.1:5000
```

---

## 🔁 DVC Pipeline
Reproduce pipeline:
```bash
dvc repro
```

Visualize pipeline:
```bash
dvc dag
```

---

## 🧪 Hyperparameter Tuning
Hyperparameter tuning is implemented using Hyperband/AutoML.

Tuned parameters include:
* Learning rate
* Batch size
* CNN depth
* Dropout rate

---

## 📈 Model Performance

![Working Model](https://raw.githubusercontent.com/nidhik5/Sign_to_text/main/images/model_output.jpeg)

---

## 🌐 Try it in your browser
The trained Deep-Progressive CNN runs client-side (no server) on the portfolio site: https://nidhik5.github.io/portfolio/sign-demo/

---

## ⚠️ Known limitations
**1. Input scaling.** `data_versioning/src/preprocess.py` already divides pixels by 255, and `Deep_Progressive_CNN.ipynb` divides by 255 again. The saved model (`saved_models/deep_progressive_model.h5`) was therefore trained on `pixel / 65025`, and it only predicts correctly on inputs scaled the same way. When using the saved weights, feed `x / 255 / 255` (or remove one of the two divisions and retrain).

**2. The reported accuracy is not an independent test result.** The notebook passes `validation_data=(x_test, y_test)`, so `sign_mnist_test.csv` also drives checkpointing, early stopping and learning-rate reduction. The "Test Accuracy: 99.90%" printed at the end equals the best validation accuracy because it is the same data. Treat it as a validation figure. A fair estimate needs a separate held-out set that is not used for model selection (ideally split by signer, which this dataset does not label).

**3. Webcam images.** The model was trained on 28×28 Sign-MNIST images only. Photos from a webcam differ a lot in background, lighting and framing, so expect much lower accuracy there.

---

## 🛠 Tech Stack
* Python
* TensorFlow / Keras
* MLflow
* DVC
* Docker
* Jupyter Notebook
* Pandas
* NumPy
* Scikit-learn

---

## 📌 Future Improvements
* Real-time webcam ASL recognition
* FastAPI deployment
* CI/CD integration
* Cloud model registry
* ONNX/TensorRT optimization

---

## 🤝 Contributing
Contributions are welcome.
1. Fork the repository
2. Create a feature branch
3. Commit changes
4. Open a pull request

---

## 📜 License
This project is licensed under the MIT License.
