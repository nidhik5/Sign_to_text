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

Add your model screenshots or prediction results below.

```md
![Working Model](https://raw.githubusercontent.com/nidhik5/Sign_to_text/main/images/model_output.jpeg)
```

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
