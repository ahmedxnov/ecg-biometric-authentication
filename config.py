import os

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
FEATURES_DATA_DIR = os.path.join(DATA_DIR, 'features')

os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
os.makedirs(FEATURES_DATA_DIR, exist_ok=True)

SAMPLING_RATE = 1000
FILTER_LOWCUT = 0.5
FILTER_HIGHCUT = 50
FILTER_ORDER = 5

WINDOW_SIZE = 300
R_PEAK_WINDOW = 100

AC_DCT_COEFFICIENTS = 20
WAVELET_FAMILY = 'db4'
WAVELET_LEVEL = 4
WAVELET_FEATURES = 20

SVM_KERNEL_OPTIONS = ['linear', 'poly', 'rbf']
SVM_C_VALUES = [0.1, 1, 10, 100]
SVM_GAMMA_VALUES = ['scale', 'auto', 0.001, 0.01, 0.1, 1]
CROSS_VALIDATION_FOLDS = 5
TEST_SIZE = 0.2
RANDOM_STATE = 42

AUTH_THRESHOLD = 0.7
SUBJECTS = {
    '001': {
        'name': 'Patient 001',
        'age': 81,
        'sex': 'Female',
        'info': 'Diagnosis: Myocardial infarction'
    },
    '015': {
        'name': 'Patient 015',
        'age': 64,
        'sex': 'Male',
        'info': 'Diagnosis: Healthy control'
    },
    '008': {
        'name': 'Patient 008', 
        'age': 75,
        'sex': 'Male',
        'info': 'Diagnosis: Myocardial infarction'
    },
    '026': {
        'name': 'Patient 026',
        'age': 59,
        'sex': 'Male',
        'info': 'Diagnosis: Dysrhythmia'
    },
    '069': {
        'name': 'Patient 069',
        'age': 65,
        'sex': 'Female',
        'info': 'Diagnosis: Cardiomyopathy'
    }
}

UI_TITLE = "ECG Info Lock - Biometric Authentication"
UI_WIDTH = 800
UI_HEIGHT = 600 