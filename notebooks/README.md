# Sign Language Recognition - Model Notebooks

This directory contains Jupyter notebooks for training and comparing CNN architectures for Sign Language (MNIST) recognition.

## Notebooks

### 1. Sign_to_text.ipynb (Original)
The original shallow-wide CNN implementation with:
- **Architecture**: 3 convolutional blocks (128→256→64 filters)
- **Pooling**: MaxPooling + Flatten
- **Dense layers**: 32→32 units
- **Optimizer**: SGD
- **Parameters**: 465,820
- **Performance**: ~97.2% validation accuracy

### 2. Deep_Progressive_CNN.ipynb (New)
A deeper CNN with progressive filter growth:
- **Architecture**: 4 convolutional blocks (32→64→128→256 filters)
- **Convolutional layers**: 8 layers with paired convolutions per block
- **Pooling**: GlobalAveragePooling2D (better generalization)
- **Dense layers**: 128→64 units (larger capacity)
- **Optimizer**: Adam with learning rate scheduling
- **Parameters**: ~450-500K
- **Target Performance**: 95-98% validation accuracy

**Key Improvements**:
- Progressive filter growth for gradual feature abstraction
- Deeper network for more complex pattern learning
- GlobalAveragePooling reduces overfitting
- Adam optimizer for faster convergence

**Google Colab Compatible**: Includes Google Drive mounting for saving models

### 3. Model_Comparison.ipynb
Comprehensive comparison between both architectures:
- Side-by-side architecture comparison
- Training curve visualization
- Test set performance evaluation
- Confusion matrices
- Classification reports
- Sample prediction comparisons

## Usage

### Training on Google Colab

1. Upload `Deep_Progressive_CNN.ipynb` to Google Colab
2. Change runtime to GPU: **Runtime** → **Change runtime type** → **T4 GPU** or **L4 GPU**
3. Run all cells (training takes 10-30 minutes on GPU)
4. Download trained models from Google Drive to local `saved_models/` directory

### Training Locally

1. Ensure you have TensorFlow installed: `pip install -r ../requirements.txt`
2. Open notebook in Jupyter Lab or VS Code
3. Comment out the Google Drive mount cell
4. Update `SAVE_DIR` to a local path
5. Run all cells (training takes 2-4 hours on CPU)

### Comparing Models

1. Ensure both models are trained and saved
2. Update model paths in `Model_Comparison.ipynb` if needed
3. Run the comparison notebook to see detailed analysis

## Expected Results

| Model | Convolutional Layers | Parameters | Validation Accuracy |
|-------|---------------------|------------|-------------------|
| Shallow-Wide (Original) | 3 | 465,820 | ~97.2% |
| Deep-Progressive (New) | 8 | ~450-500K | 95-98% |

## Data Requirements

All notebooks expect data in one of these locations:
- Preprocessed: `../data_versioning/data/processed/` (via DVC pipeline)
- Raw: `../sign_mnist_train.csv/` and `../sign_mnist_test.csv/`

## Architecture Comparison

```
Original (Shallow-Wide):
Input → [BN → Conv(128) → Drop → Pool] → [BN → Conv(256) → Drop → Pool] 
     → [BN → Conv(64) → Drop → Pool] → Flatten → Dense(32) → Dense(32) → Output(24)

New (Deep-Progressive):
Input → [Conv(32) → BN → Conv(32) → BN → Pool → Drop]
     → [Conv(64) → BN → Conv(64) → BN → Pool → Drop]
     → [Conv(128) → BN → Conv(128) → BN → Pool → Drop]
     → [Conv(256) → BN → Drop]
     → GlobalAvgPool → Dense(128) → Drop → Dense(64) → Drop → Output(24)
```

## Files Generated After Training

```
saved_models/
├── deep_progressive_model.h5              # Full trained model
├── deep_progressive_architecture.json     # Model architecture
├── deep_progressive_history.json          # Training history
├── deep_progressive_metrics.json          # Final metrics
├── training_curves.png                    # Training visualization
└── model_comparison.png                   # Comparison chart
```

## Next Steps

1. Train the Deep-Progressive CNN using Google Colab
2. Download the trained model artifacts
3. Run the comparison notebook
4. Analyze results and document findings
5. Consider hyperparameter tuning if needed

## Notes

- Both notebooks use the same data augmentation for fair comparison
- Random seeds are set for reproducibility
- Early stopping and learning rate reduction are enabled
- Model checkpointing saves the best model based on validation accuracy
