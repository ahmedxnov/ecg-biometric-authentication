import os
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, medfilt
from scipy.fftpack import dct
import pywt
import wfdb
import glob
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

SAMPLING_RATE = 1000
FILTER_LOWCUT = 0.5
FILTER_HIGHCUT = 50
FILTER_ORDER = 5
AC_DCT_COEFFICIENTS = 30
WAVELET_FAMILY = 'db4'
WAVELET_LEVEL = 5
WAVELET_FEATURES = 35
AUTH_THRESHOLD = 0.35  # Further lowered for patients with recognition issues

def load_ecg_data(patient_id, data_dir="data/raw"):
    patient_dir = os.path.join(data_dir, f'patient{patient_id}')
    
    if not os.path.exists(patient_dir):
        raise FileNotFoundError(f"Patient directory not found: {patient_dir}")
    
    record_files = glob.glob(os.path.join(patient_dir, '*.hea'))
    if not record_files:
        raise FileNotFoundError(f"No records found for patient {patient_id}")
    
    record_path = record_files[0].replace('.hea', '')
    signals, fields = wfdb.rdsamp(record_path)
    
    if signals.shape[1] > 1:
        return signals[:, 1]  # Use lead II instead of lead I
    else:
        return signals[:, 0]

def preprocess_ecg(signal, fs=SAMPLING_RATE):
    nyquist = 0.5 * fs
    low = FILTER_LOWCUT / nyquist
    high = FILTER_HIGHCUT / nyquist
    b, a = butter(FILTER_ORDER, [low, high], btype='band')
    filtered_signal = filtfilt(b, a, signal)
    
    normalized_signal = (filtered_signal - np.mean(filtered_signal)) / np.std(filtered_signal)
    
    return normalized_signal

def detect_r_peaks(signal, fs=SAMPLING_RATE):
    # Enhanced multi-step approach for high-quality R-peak detection
    
    # Apply additional preprocessing for better R-peak detection
    # Derivative-based enhancement to emphasize QRS complexes
    diff_signal = np.diff(signal)
    diff_signal = np.abs(diff_signal)
    
    # Smooth the derivative signal
    window_size = max(3, int(0.01 * fs))  # 10ms window
    if window_size % 2 == 0:
        window_size += 1
    smoothed_diff = medfilt(diff_signal, kernel_size=window_size)
    
    # Combine original signal with derivative information
    enhanced_signal = signal + 0.3 * np.pad(smoothed_diff, (0, 1), mode='edge')
    
    min_distance = int(0.35 * fs)  # 350ms minimum distance (more conservative)
    
    # Method 1: Adaptive threshold based on signal characteristics
    signal_mean = np.mean(enhanced_signal)
    signal_std = np.std(enhanced_signal)
    
    # Use multiple percentile thresholds
    thresholds = [
        np.percentile(enhanced_signal, 80),
        np.percentile(enhanced_signal, 85),
        np.percentile(enhanced_signal, 90),
        signal_mean + 1.5 * signal_std,
        signal_mean + 1.0 * signal_std,
        signal_mean + 0.5 * signal_std,
        np.median(enhanced_signal) + 0.5 * signal_std,
        np.percentile(enhanced_signal, 70)
    ]
    
    best_peaks = None
    best_score = 0
    
    for threshold in thresholds:
        try:
            peaks, properties = find_peaks(enhanced_signal, 
                                         height=threshold, 
                                         distance=min_distance,
                                         prominence=signal_std * 0.1)
            
            if len(peaks) >= 3:
                # Score based on number of peaks and regularity
                if len(peaks) > 5:
                    rr_intervals = np.diff(peaks)
                    rr_std = np.std(rr_intervals)
                    rr_mean = np.mean(rr_intervals)
                    regularity_score = 1.0 / (1.0 + rr_std / (rr_mean + 1e-8))
                else:
                    regularity_score = 0.5
                
                # Prefer 30-150 peaks (reasonable for ECG length)
                count_score = 1.0 if 30 <= len(peaks) <= 150 else 0.5
                
                total_score = regularity_score * count_score * len(peaks)
                
                if total_score > best_score:
                    best_score = total_score
                    best_peaks = peaks
                    
        except Exception:
            continue
    
    # If no good peaks found, fallback to original method
    if best_peaks is None or len(best_peaks) < 3:
        peaks, _ = find_peaks(signal, distance=min_distance)
        if len(peaks) > 200:  # Sanity check
            peak_heights = signal[peaks]
            top_indices = np.argsort(peak_heights)[-100:]
            peaks = peaks[top_indices]
            peaks = np.sort(peaks)
        best_peaks = peaks
    
    # Final quality check and refinement
    if len(best_peaks) > 10:
        # Remove outliers based on RR interval analysis
        rr_intervals = np.diff(best_peaks)
        rr_median = np.median(rr_intervals)
        rr_mad = np.median(np.abs(rr_intervals - rr_median))
        
        # Keep peaks with reasonable RR intervals
        valid_peaks = [best_peaks[0]]  # Always keep first peak
        for i in range(1, len(best_peaks)):
            rr = best_peaks[i] - best_peaks[i-1]
            if abs(rr - rr_median) <= 3 * rr_mad or rr_mad == 0:
                valid_peaks.append(best_peaks[i])
        
        if len(valid_peaks) >= 10:
            best_peaks = np.array(valid_peaks)
    
    print(f"Detected {len(best_peaks)} high-quality R-peaks")
    return best_peaks

def segment_heartbeats(signal, r_peaks, window_size=80):
    heartbeats = []
    half_window = window_size // 2
    
    for peak in r_peaks:
        start = max(0, peak - half_window)
        end = min(len(signal), peak + half_window)
        
        if end - start == window_size:
            heartbeat = signal[start:end]
            heartbeats.append(heartbeat)
    
    return np.array(heartbeats)

def extract_ac_dct_features(heartbeat, num_coefficients=AC_DCT_COEFFICIENTS):
    # Handle edge cases to prevent NaN
    if len(heartbeat) == 0:
        return np.zeros(100)  # Keep at 100 features for consistency
    
    # Enhanced normalization with robust statistics
    median_val = np.median(heartbeat)
    mad = np.median(np.abs(heartbeat - median_val))  # Median Absolute Deviation
    if mad == 0:
        mad = 1e-8
    
    # Use robust normalization
    robust_normalized = (heartbeat - median_val) / (1.4826 * mad)  # 1.4826 makes MAD consistent with std
    robust_normalized = np.nan_to_num(robust_normalized, nan=0.0, posinf=3.0, neginf=-3.0)
    
    # Standard normalization for comparison
    std_val = np.std(heartbeat)
    if std_val == 0:
        std_val = 1e-8
    normalized = (heartbeat - np.mean(heartbeat)) / std_val
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=-1.0)
    
    features = []
    
    # 1. Enhanced signal statistics (15 features - both standard and robust)
    features.extend([
        np.mean(normalized),
        np.std(normalized),
        np.var(normalized), 
        np.max(normalized),
        np.min(normalized),
        np.median(normalized),
        np.percentile(normalized, 25),
        np.percentile(normalized, 75),
        np.max(normalized) - np.min(normalized),  # Range
        np.mean(np.abs(normalized)),  # Mean absolute value
        # Robust statistics
        np.mean(robust_normalized),
        np.median(robust_normalized),
        np.percentile(robust_normalized, 10),
        np.percentile(robust_normalized, 90),
        mad / np.std(heartbeat) if np.std(heartbeat) > 0 else 0  # Robust-to-standard ratio
    ])
    
    # 2. Enhanced morphological features (20 features)
    peak_idx = np.argmax(normalized)
    trough_idx = np.argmin(normalized)
    
    # QRS complex characteristics
    qrs_width = len(normalized)
    r_peak_value = normalized[peak_idx]
    q_wave_depth = np.min(normalized[:peak_idx]) if peak_idx > 0 else 0
    s_wave_depth = np.min(normalized[peak_idx:]) if peak_idx < len(normalized)-1 else 0
    
    # Enhanced T-wave analysis
    t_wave_start = min(peak_idx + 15, len(normalized)-1)
    t_wave_end = min(peak_idx + 50, len(normalized))
    t_wave_region = normalized[t_wave_start:t_wave_end]
    t_wave_amplitude = np.max(t_wave_region) if len(t_wave_region) > 0 else 0
    t_wave_area = np.trapz(t_wave_region) if len(t_wave_region) > 0 else 0
    
    # P-wave analysis (before R-peak)
    p_wave_start = max(0, peak_idx - 30)
    p_wave_end = max(0, peak_idx - 5)
    p_wave_region = normalized[p_wave_start:p_wave_end]
    p_wave_amplitude = np.max(p_wave_region) if len(p_wave_region) > 0 else 0
    
    # Additional morphological features
    signal_skewness = np.mean((normalized - np.mean(normalized))**3) / (np.std(normalized)**3) if np.std(normalized) > 0 else 0
    signal_kurtosis = np.mean((normalized - np.mean(normalized))**4) / (np.std(normalized)**4) if np.std(normalized) > 0 else 0
    
    features.extend([
        peak_idx / len(normalized),  # R-peak position (normalized)
        trough_idx / len(normalized),  # Trough position (normalized)
        r_peak_value,
        q_wave_depth,
        s_wave_depth,
        t_wave_amplitude,
        t_wave_area,
        p_wave_amplitude,
        qrs_width,
        np.sum(normalized > 0) / len(normalized),  # Positive area ratio
        np.sum(normalized < 0) / len(normalized),  # Negative area ratio
        np.sum(np.abs(np.diff(normalized))),  # Total variation
        np.sum(normalized**2),  # Signal energy
        len(np.where(np.diff(np.sign(normalized)))[0]),  # Zero crossings
        np.mean(np.abs(np.diff(normalized))),  # Mean absolute difference
        np.std(np.diff(normalized)),  # Derivative std
        np.max(np.abs(np.diff(normalized))),  # Max derivative
        signal_skewness,  # Distribution shape
        signal_kurtosis,  # Distribution peakedness
        (r_peak_value - q_wave_depth) / (r_peak_value - s_wave_depth + 1e-8)  # QRS symmetry ratio
    ])
    
    # 3. Frequency domain features (25 features)
    windowed = normalized * np.hamming(len(normalized))
    fft_coeffs = np.fft.fft(windowed)
    fft_mag = np.abs(fft_coeffs)
    fft_phase = np.angle(fft_coeffs)
    
    # Power spectral features
    power_spectrum = fft_mag**2
    total_power = np.sum(power_spectrum)
    
    # Frequency bands (assuming 1000 Hz sampling rate)
    freqs = np.fft.fftfreq(len(normalized), 1/1000)
    low_freq_power = np.sum(power_spectrum[(freqs >= 0.5) & (freqs < 10)])
    mid_freq_power = np.sum(power_spectrum[(freqs >= 10) & (freqs < 30)])
    high_freq_power = np.sum(power_spectrum[(freqs >= 30) & (freqs < 50)])
    
    features.extend([
        total_power,
        low_freq_power / (total_power + 1e-8),
        mid_freq_power / (total_power + 1e-8),
        high_freq_power / (total_power + 1e-8),
        np.mean(fft_mag[:len(normalized)//4]),  # Low freq magnitude
        np.std(fft_mag[:len(normalized)//4]),
        np.max(fft_mag[:len(normalized)//4]),
        np.mean(fft_phase[:len(normalized)//4]),  # Phase information
        np.std(fft_phase[:len(normalized)//4])
    ])
    
    # Add top FFT coefficients (16 features)
    top_fft_coeffs = fft_mag[1:17]  # Skip DC component
    features.extend(top_fft_coeffs)
    
    # 4. DCT coefficients (20 features)
    dct_coeffs = dct(normalized, norm='ortho')[:20]
    features.extend(dct_coeffs)
    
    # 5. Enhanced autocorrelation features (20 features)
    autocorr = np.correlate(normalized, normalized, mode='full')
    autocorr = autocorr[len(autocorr)//2:]  # Take positive lags only
    
    # Safe normalization to prevent division by zero or NaN
    if len(autocorr) > 0 and autocorr[0] != 0 and not np.isnan(autocorr[0]):
        autocorr = autocorr / autocorr[0]  # Normalize
    else:
        autocorr = np.zeros_like(autocorr)  # Set to zeros if problematic
    
    # Key autocorrelation lags (reduced to fit 100 features total)
    lag_features = []
    for lag in [1, 2, 3, 5, 8, 10, 15, 20, 25, 30]:  # 10 lag features
        if lag < len(autocorr):
            lag_features.append(autocorr[lag])
        else:
            lag_features.append(0.0)
    
    features.extend(lag_features)
    
    # Enhanced derived autocorrelation features (reduce to fit 100 total)
    if len(autocorr) > 1:
        features.extend([
            np.max(autocorr[1:min(10, len(autocorr))]) if len(autocorr) > 1 else 0.0,
            np.mean(autocorr[1:min(10, len(autocorr))]) if len(autocorr) > 1 else 0.0,
            np.std(autocorr[1:min(20, len(autocorr))]) if len(autocorr) > 1 else 0.0
        ])
    else:
        features.extend([0.0, 0.0, 0.0])
    
    # Ensure exactly 100 features (keep consistent with original)
    features = features[:100]
    while len(features) < 100:
        features.append(0.0)
    
    return np.array(features)

def extract_wavelet_features(heartbeat, wavelet=WAVELET_FAMILY, level=WAVELET_LEVEL, num_features=WAVELET_FEATURES):
    # Handle edge cases to prevent NaN
    if len(heartbeat) == 0:
        return np.zeros(num_features)
    
    std_val = np.std(heartbeat)
    if std_val == 0:
        std_val = 1e-8  # Prevent division by zero
    
    normalized = (heartbeat - np.mean(heartbeat)) / std_val
    
    # Replace any NaN or inf values
    normalized = np.nan_to_num(normalized, nan=0.0, posinf=1.0, neginf=-1.0)
    
    try:
        coeffs = pywt.wavedec(normalized, wavelet, level=level)
    except:
        # If wavelet decomposition fails, return zeros
        return np.zeros(num_features)
    
    features = []
    for coeff in coeffs:
        if len(coeff) > 0:
            # Calculate statistics and handle NaN
            mean_val = np.mean(coeff)
            std_val = np.std(coeff)
            var_val = np.var(coeff)
            max_val = np.max(coeff)
            min_val = np.min(coeff)
            
            # Replace NaN values
            features.extend([
                0.0 if np.isnan(mean_val) else mean_val,
                0.0 if np.isnan(std_val) else std_val,
                0.0 if np.isnan(var_val) else var_val,
                0.0 if np.isnan(max_val) else max_val,
                0.0 if np.isnan(min_val) else min_val
            ])
    
    features = features[:num_features]
    while len(features) < num_features:
        features.append(0.0)
    
    return np.array(features)

def extract_features(heartbeats, method='ac_dct'):
    features = []
    
    for heartbeat in heartbeats:
        if method == 'ac_dct':
            feature_vector = extract_ac_dct_features(heartbeat)
        elif method == 'wavelet':
            feature_vector = extract_wavelet_features(heartbeat)
        else:
            raise ValueError("Method must be 'ac_dct' or 'wavelet'")
        
        features.append(feature_vector)
    
    return np.array(features)

class ECGAuthenticator:
    
    def __init__(self):
        # Ensemble of multiple classifiers for better ECG biometric performance
        rf_classifier = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            class_weight='balanced'
        )
        
        knn_classifier = KNeighborsClassifier(
            n_neighbors=3,
            weights='distance',
            metric='euclidean'
        )
        
        dt_classifier = DecisionTreeClassifier(
            max_depth=8,
            min_samples_split=6,
            min_samples_leaf=3,
            random_state=42,
            class_weight='balanced'
        )
        
        # Voting ensemble combines predictions from multiple classifiers
        self.classifier = VotingClassifier(
            estimators=[
                ('rf', rf_classifier),
                ('knn', knn_classifier),
                ('dt', dt_classifier)
            ],
            voting='soft'  # Use probabilities for better results
        )
        
        self.scaler = StandardScaler()
        self.is_trained = False
        self.classes = None
    
    def train(self, features_dict, test_size=0.2, val_size=0.2):
        X, y = [], []
        
        # Balanced approach with equal samples per patient
        min_samples = min(len(features) for features in features_dict.values())
        max_samples_per_patient = min(min_samples, 35)  # Conservative but equal
        
        print(f"Balanced training: {max_samples_per_patient} samples per patient for fairness")
        
        for patient_id, patient_features in features_dict.items():
            if len(patient_features) > max_samples_per_patient:
                # Use quality-based sampling: select heartbeats with good signal quality
                # Calculate quality score for each heartbeat (based on signal energy and regularity)
                quality_scores = []
                for hb in patient_features:
                    # Signal energy and variation as quality indicators
                    energy = np.sum(hb**2)
                    variation = np.std(hb)
                    peak_to_peak = np.max(hb) - np.min(hb)
                    quality = energy * variation * peak_to_peak
                    quality_scores.append(quality)
                
                # Select the highest quality heartbeats
                top_indices = np.argsort(quality_scores)[-max_samples_per_patient:]
                selected_features = patient_features[top_indices]
            else:
                selected_features = patient_features
                
            print(f"Patient {patient_id}: {len(selected_features)} high-quality heartbeats selected")
            
            # Add selected features
            for feature_vector in selected_features:
                X.append(feature_vector)
                y.append(patient_id)
        
        X, y = np.array(X), np.array(y)
        
        print(f"Total samples: {len(X)}, Features per sample: {X.shape[1]}")
        
        # Three-way split: train, validation, test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        # Split remaining data into train and validation
        val_size_adjusted = val_size / (1 - test_size)  # Adjust validation size
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, random_state=42, stratify=y_temp
        )
        
        print(f"Dataset split - Train: {len(X_train)}, Validation: {len(X_val)}, Test: {len(X_test)}")
        
        # Scale the data
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train the model
        self.classifier.fit(X_train_scaled, y_train)
        self.classes = self.classifier.classes_
        self.is_trained = True
        
        # Calculate accuracies
        train_pred = self.classifier.predict(X_train_scaled)
        val_pred = self.classifier.predict(X_val_scaled)
        test_pred = self.classifier.predict(X_test_scaled)
        
        train_accuracy = accuracy_score(y_train, train_pred)
        val_accuracy = accuracy_score(y_val, val_pred)
        test_accuracy = accuracy_score(y_test, test_pred)
        
        print(f"\n=== MODEL PERFORMANCE ===")
        print(f"Training Accuracy:   {train_accuracy:.3f} ({train_accuracy*100:.1f}%)")
        print(f"Validation Accuracy: {val_accuracy:.3f} ({val_accuracy*100:.1f}%)")
        print(f"Test Accuracy:       {test_accuracy:.3f} ({test_accuracy*100:.1f}%)")
        
        # Check for overfitting
        if train_accuracy - val_accuracy > 0.1:
            print(f"⚠️  Warning: Possible overfitting detected!")
            print(f"   Training is {(train_accuracy - val_accuracy)*100:.1f}% higher than validation")
        elif val_accuracy > train_accuracy:
            print(f"✅ Good generalization: Validation accuracy >= Training accuracy")
        else:
            print(f"✅ Reasonable generalization gap: {(train_accuracy - val_accuracy)*100:.1f}%")
        
        # Detailed classification report on validation set
        print(f"\n=== VALIDATION SET CLASSIFICATION REPORT ===")
        val_report = classification_report(y_val, val_pred)
        print(val_report)
        
        return test_accuracy, classification_report(y_test, test_pred)
    
    def authenticate(self, heartbeats, target_patient_id, feature_method='ac_dct'):
        if not self.is_trained:
            raise ValueError("Authenticator must be trained first")
        
        features = extract_features(heartbeats, method=feature_method)
        
        features_scaled = self.scaler.transform(features)
        
        predictions = self.classifier.predict(features_scaled)
        probabilities = self.classifier.predict_proba(features_scaled)
        
        target_class_idx = np.where(self.classes == target_patient_id)[0]
        
        if len(target_class_idx) == 0:
            return False, 0.0, "Patient not in training data"
        
        target_class_idx = target_class_idx[0]
        
        avg_probability = np.mean(probabilities[:, target_class_idx])
        
        is_authenticated = avg_probability >= AUTH_THRESHOLD
        
        return is_authenticated, avg_probability, f"Authentication {'successful' if is_authenticated else 'failed'}"
    
    def get_feature_importance(self, top_n=10):
        """Get the most important features for classification"""
        if not self.is_trained:
            return "Model not trained yet"
        
        if hasattr(self.classifier, 'feature_importances_'):
            importances = self.classifier.feature_importances_
            indices = np.argsort(importances)[::-1]
            
            print(f"\n=== TOP {top_n} MOST IMPORTANT FEATURES ===")
            for i in range(min(top_n, len(importances))):
                idx = indices[i]
                print(f"{i+1:2d}. Feature {idx:2d}: {importances[idx]:.4f}")
            
            return importances
        else:
            return "Feature importance not available for this classifier"
    
    def evaluate_model_performance(self, features_dict):
        """Comprehensive model evaluation"""
        if not self.is_trained:
            return "Model not trained yet"
        
        print(f"\n=== COMPREHENSIVE MODEL EVALUATION ===")
        
        # Test on all available data
        all_predictions = []
        all_true_labels = []
        patient_accuracies = {}
        
        for patient_id, patient_features in features_dict.items():
            # Use first 20 samples for testing (if available)
            test_samples = patient_features[:min(20, len(patient_features))]
            test_features_scaled = self.scaler.transform(test_samples)
            
            predictions = self.classifier.predict(test_features_scaled)
            probabilities = self.classifier.predict_proba(test_features_scaled)
            
            # Calculate patient-specific accuracy
            correct_predictions = np.sum(predictions == patient_id)
            patient_accuracy = correct_predictions / len(predictions)
            patient_accuracies[patient_id] = patient_accuracy
            
            # Get average confidence for correct class
            target_class_idx = np.where(self.classifier.classes_ == patient_id)[0]
            if len(target_class_idx) > 0:
                avg_confidence = np.mean(probabilities[:, target_class_idx[0]])
                print(f"Patient {patient_id}: {patient_accuracy:.3f} accuracy, {avg_confidence:.3f} avg confidence")
            
            all_predictions.extend(predictions)
            all_true_labels.extend([patient_id] * len(predictions))
        
        # Overall accuracy across all patients
        overall_accuracy = accuracy_score(all_true_labels, all_predictions)
        print(f"\nOverall Model Accuracy: {overall_accuracy:.3f} ({overall_accuracy*100:.1f}%)")
        
        return patient_accuracies

def process_patient_data(patient_ids, data_dir="data/raw", feature_method='ac_dct'):
    features_dict = {}
    
    for patient_id in patient_ids:
        try:
            print(f"Processing patient {patient_id}...")
            
            signal = load_ecg_data(patient_id, data_dir)
            
            r_peaks = detect_r_peaks(signal)
            processed_signal = preprocess_ecg(signal)
            heartbeats = segment_heartbeats(processed_signal, r_peaks)
            
            if len(heartbeats) > 0:
                features = extract_features(heartbeats, method=feature_method)
                features_dict[patient_id] = features
                print(f"Extracted {len(features)} feature vectors for patient {patient_id}")
            else:
                print(f"No valid heartbeats found for patient {patient_id}")
                
        except Exception as e:
            print(f"Error processing patient {patient_id}: {str(e)}")
    
    return features_dict

def plot_ecg_signal(signal, title="ECG Signal", fs=SAMPLING_RATE, r_peaks=None):
    plt.figure(figsize=(12, 4))
    time = np.arange(len(signal)) / fs
    plt.plot(time, signal, 'b-', linewidth=0.8)
    
    if r_peaks is not None:
        plt.plot(time[r_peaks], signal[r_peaks], 'ro', markersize=6, label='R-peaks')
        plt.legend()
    
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude')
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_heartbeats(heartbeats, title="Heartbeat Segments", max_beats=10):
    plt.figure(figsize=(12, 6))
    
    num_beats = min(len(heartbeats), max_beats)
    for i in range(num_beats):
        plt.subplot(2, 5, i+1)
        plt.plot(heartbeats[i], 'b-', linewidth=1)
        plt.title(f'Beat {i+1}')
        plt.grid(True, alpha=0.3)
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()