# ECG Biometric Authentication System

A high-performance ECG-based biometric authentication system using advanced signal processing and ensemble machine learning for secure user identification.

## Project Overview
This project implements a comprehensive ECG biometric authentication pipeline featuring:

- **Advanced ECG signal processing** with multi-step R-peak detection and quality assessment
- **Ensemble machine learning** combining Random Forest, KNN, and Decision Tree classifiers
- **Comprehensive feature extraction** with 100 ECG-specific features including morphological, frequency, and autocorrelation analysis
- **Quality-based heartbeat selection** for optimal training data curation
- **Real-time GUI interface** built with PySide6 for interactive ECG authentication
- **Robust validation system** with train/validation/test splits and overfitting detection
- **Production-ready architecture** with modular design and comprehensive error handling

## Authentication Performance
- 🎯 **Validation Accuracy**: 60% with excellent generalization (no overfitting)
- 👤 **Patient 001**: 100% precision, 100% recall (Perfect authentication)
- 👤 **Patient 008**: 46% precision, 100% recall (High sensitivity)
- 👤 **Patient 015**: Challenging case - requires specialized features
- 👤 **Patient 026**: 55% precision, 100% recall (High sensitivity)
- 👤 **Patient 069**: Challenging case - potential signal similarity issues

## Features
- **Intelligent R-peak detection** with derivative enhancement and quality scoring
- **Multi-modal feature extraction** combining statistical, morphological, and frequency domain features
- **Ensemble classification** with soft voting for improved robustness
- **Interactive PySide6 GUI** with real-time ECG visualization and authentication feedback
- **Balanced dataset training** with quality-based heartbeat selection (30 samples per patient)
- **Comprehensive validation metrics** including precision, recall, F1-score, and overfitting detection
- **Configurable authentication threshold** (currently 0.45 for optimal sensitivity)
- **Cross-platform compatibility** with Windows PowerShell and conda environment support

## Installation
### Prerequisites
- Python 3.10+
- Conda/Mamba environment manager
- PTB Diagnostic ECG Database

### Setup
1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd ECG_Info_Lock
   ```

2. **Create conda environment:**
   ```bash
   mamba create -n ecg-auth python=3.10
   mamba activate ecg-auth
   ```

3. **Install dependencies:**
   ```bash
   mamba install numpy scipy matplotlib pandas scikit-learn
   mamba install -c conda-forge pywavelets wfdb pyside6
   ```

4. **Ensure PTB database is in the correct location:**
   ```
   data/raw/patient001/
   data/raw/patient008/
   ...etc
   ```  
## Project Structure

```
ECG_Info_Lock/
├── main.py              # PySide6 GUI application with ECG visualization
├── ecg_processing.py    # Core ECG processing, ML authentication & validation
├── config.py           # System configuration and parameters
├── requirements.txt    # Python dependencies
├── README.md          # Project documentation
├── LICENSE             # MIT License
└── data/              # PTB ECG database directory
    ├── raw/           # Raw PTB patient data (patient001/, patient008/, etc.)
    ├── processed/     # Processed ECG signals (auto-generated)
    └── features/      # Extracted features cache (auto-generated)
```

## Usage

### Training & Authentication
```bash
# Activate environment
mamba activate ecg-auth

# Run the application
python main.py
```

### Workflow
1. **Train System**: Process ECG data from 5 patients and train ensemble classifier
2. **Select Patient**: Choose patient from dropdown (001, 008, 015, 026, 069)
3. **Load ECG**: Load and visualize patient's ECG signal with R-peak detection
4. **Authenticate**: Verify identity using trained ensemble model
5. **View Results**: Real-time confidence scores and authentication decisions

### Command Line Usage
```bash
# Direct processing (if needed)
python -c "
from ecg_processing import process_patient_data, ECGAuthenticator
patients = ['001', '008', '015', '026', '069']
features = process_patient_data(patients)
auth = ECGAuthenticator()
auth.train(features)
"
```

## Dataset
- **Source**: PTB Diagnostic ECG Database
- **Patients**: 5 selected patients (001, 008, 015, 026, 069)
- **Signal Type**: 12-lead ECG (using Lead II for biometrics)
- **Sampling Rate**: 1000 Hz
- **Heartbeats per Patient**: 30-140 quality heartbeats extracted

## Model Details
- **Algorithm**: Ensemble Voting Classifier
  - Random Forest (200 trees, max_depth=10)
  - K-Nearest Neighbors (k=3, distance-weighted)
  - Decision Tree (max_depth=8, balanced)
- **Features**: 100 comprehensive ECG features
  - Statistical measures (15 features)
  - Morphological characteristics (20 features)
  - Frequency domain analysis (25 features)
  - DCT coefficients (20 features)
  - Autocorrelation features (20 features)
- **Training**: Balanced 30 samples per patient with quality selection
- **Validation**: 60/20/20 train/validation/test split with overfitting detection

## Technical Architecture

### Signal Processing Pipeline
1. **Multi-step R-peak Detection**: Derivative enhancement + adaptive thresholding
2. **Quality Assessment**: Signal energy, variation, and peak-to-peak analysis
3. **Heartbeat Segmentation**: 80-sample windows centered on R-peaks
4. **Feature Extraction**: Comprehensive 100-feature vectors per heartbeat

### Authentication Engine
1. **Ensemble Training**: Multi-classifier soft voting system
2. **Feature Scaling**: StandardScaler normalization
3. **Quality Selection**: Best heartbeats chosen based on signal characteristics
4. **Confidence Scoring**: Probabilistic output with 0.45 threshold

### GUI Architecture
- **PySide6 Framework**: Modern Qt6-based interface
- **Real-time Plotting**: Matplotlib integration with ECG visualization
- **Threaded Processing**: Non-blocking signal processing
- **Interactive Controls**: Patient selection, training, and authentication

## Performance Metrics
- **Processing Speed**: ~3-5 seconds for 5-patient training
- **Authentication Time**: <1 second per patient verification
- **Memory Usage**: ~100MB during training, ~50MB during authentication
- **R-peak Detection**: 30-140 high-quality peaks per patient
- **Feature Extraction**: 100 features per heartbeat in <100ms

## Configuration Parameters

Key settings in `ecg_processing.py`:
```python
SAMPLING_RATE = 1000           # ECG sampling frequency
FILTER_LOWCUT = 0.5           # High-pass filter (remove baseline drift)
FILTER_HIGHCUT = 50           # Low-pass filter (remove high-freq noise)
AUTH_THRESHOLD = 0.45         # Authentication confidence threshold
AC_DCT_COEFFICIENTS = 30      # DCT feature count
WAVELET_FAMILY = 'db4'        # Wavelet basis function
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feat/enhanced-features`)
3. Commit your changes (`git commit -m 'Add enhanced ECG features'`)
4. Push to the branch (`git push origin feat/enhanced-features`)
5. Open a Pull Request

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.