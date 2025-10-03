import sys
import os
import numpy as np
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFrame, QComboBox, QTextEdit, QTabWidget,
    QProgressBar, QMessageBox, QSplitter
)
from PySide6.QtCore import Qt, QTimer, QThread, Signal
from PySide6.QtGui import QFont
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from ecg_processing import (
    load_ecg_data, preprocess_ecg, detect_r_peaks, segment_heartbeats,
    extract_features, ECGAuthenticator, process_patient_data
)

AVAILABLE_PATIENTS = ['001', '008', '015', '026', '069']

PATIENT_INFO = {
    '001': {'name': 'Patient 001', 'age': 81, 'sex': 'Female'},
    '008': {'name': 'Patient 008', 'age': 65, 'sex': 'Male'},
    '015': {'name': 'Patient 015', 'age': 64, 'sex': 'Male'},
    '026': {'name': 'Patient 026', 'age': 58, 'sex': 'Female'},
    '069': {'name': 'Patient 069', 'age': 72, 'sex': 'Male'},
}

class ECGPlotWidget(FigureCanvas):
    
    def __init__(self, parent=None):
        self.figure = Figure(figsize=(10, 4))
        super().__init__(self.figure)
        self.setParent(parent)
        
        self.axes = self.figure.add_subplot(111)
        self.axes.grid(True, alpha=0.3)
        
    def plot_signal(self, signal, title="ECG Signal", fs=1000, r_peaks=None):
        self.axes.clear()
        
        if signal is not None:
            time = np.arange(len(signal)) / fs
            self.axes.plot(time, signal, 'b-', linewidth=0.8)
            
            if r_peaks is not None:
                self.axes.plot(time[r_peaks], signal[r_peaks], 'ro', markersize=4, label='R-peaks')
                self.axes.legend()
            
            self.axes.set_xlabel('Time (s)')
            self.axes.set_ylabel('Amplitude')
            self.axes.set_title(title)
            self.axes.grid(True, alpha=0.3)
        
        self.figure.tight_layout()
        self.draw()
    
    def plot_heartbeats(self, heartbeats, title="Heartbeat Segments"):
        self.axes.clear()
        
        if heartbeats is not None and len(heartbeats) > 0:
            max_beats = min(len(heartbeats), 10)
            for i in range(max_beats):
                self.axes.plot(heartbeats[i], alpha=0.7, linewidth=1)
            
            self.axes.set_xlabel('Samples')
            self.axes.set_ylabel('Amplitude')
            self.axes.set_title(f'{title} (showing {max_beats} beats)')
            self.axes.grid(True, alpha=0.3)
        
        self.figure.tight_layout()
        self.draw()

class ProcessingThread(QThread):
    
    progress = Signal(str)
    finished = Signal(dict)
    error = Signal(str)
    
    def __init__(self, patient_ids, feature_method):
        super().__init__()
        self.patient_ids = patient_ids
        self.feature_method = feature_method
    
    def run(self):
        try:
            self.progress.emit("Starting ECG data processing...")
            features_dict = process_patient_data(self.patient_ids, feature_method=self.feature_method)
            self.finished.emit(features_dict)
        except Exception as e:
            self.error.emit(str(e))

class MainWindow(QMainWindow):
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ECG Biometric Authentication System")
        self.setGeometry(100, 100, 1200, 800)
        
        self.current_signal = None
        self.processed_signal = None
        self.r_peaks = None
        self.heartbeats = None
        self.authenticator = ECGAuthenticator()
        self.features_dict = {}
        
        self.setup_ui()
    
    def setup_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout(central_widget)
        
        header = self.create_header()
        main_layout.addWidget(header)
        
        splitter = QSplitter(Qt.Horizontal)
        
        control_panel = self.create_control_panel()
        splitter.addWidget(control_panel)
        
        viz_panel = self.create_visualization_panel()
        splitter.addWidget(viz_panel)
        
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        
        main_layout.addWidget(splitter)
        
        self.statusBar().showMessage("Ready")
    
    def create_header(self):
        header = QFrame()
        header.setFrameStyle(QFrame.StyledPanel)
        layout = QHBoxLayout(header)
        
        title = QLabel("ECG Biometric Authentication")
        title.setFont(QFont('Arial', 16, QFont.Bold))
        layout.addWidget(title)
        
        layout.addStretch()
        
        self.train_btn = QPushButton("Train System")
        self.train_btn.clicked.connect(self.train_system)
        layout.addWidget(self.train_btn)
        
        return header
    
    def create_control_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        patient_group = QFrame()
        patient_group.setFrameStyle(QFrame.StyledPanel)
        patient_layout = QVBoxLayout(patient_group)
        
        patient_layout.addWidget(QLabel("Patient Selection:"))
        
        self.patient_combo = QComboBox()
        self.patient_combo.addItems(AVAILABLE_PATIENTS)
        self.patient_combo.currentTextChanged.connect(self.on_patient_changed)
        patient_layout.addWidget(self.patient_combo)
        
        self.patient_info_label = QLabel()
        self.update_patient_info()
        patient_layout.addWidget(self.patient_info_label)
        
        layout.addWidget(patient_group)
        
        feature_group = QFrame()
        feature_group.setFrameStyle(QFrame.StyledPanel)
        feature_layout = QVBoxLayout(feature_group)
        
        feature_layout.addWidget(QLabel("Feature Method:"))
        
        self.feature_combo = QComboBox()
        self.feature_combo.addItems(['ac_dct', 'wavelet'])
        feature_layout.addWidget(self.feature_combo)
        
        layout.addWidget(feature_group)
        
        process_group = QFrame()
        process_group.setFrameStyle(QFrame.StyledPanel)
        process_layout = QVBoxLayout(process_group)
        
        process_layout.addWidget(QLabel("ECG Processing:"))
        
        self.load_btn = QPushButton("Load ECG Data")
        self.load_btn.clicked.connect(self.load_ecg_data)
        process_layout.addWidget(self.load_btn)
        
        self.process_btn = QPushButton("Process Signal")
        self.process_btn.clicked.connect(self.process_signal)
        self.process_btn.setEnabled(False)
        process_layout.addWidget(self.process_btn)
        
        layout.addWidget(process_group)
        
        auth_group = QFrame()
        auth_group.setFrameStyle(QFrame.StyledPanel)
        auth_layout = QVBoxLayout(auth_group)
        
        auth_layout.addWidget(QLabel("Authentication:"))
        
        self.auth_btn = QPushButton("Authenticate")
        self.auth_btn.clicked.connect(self.authenticate_user)
        self.auth_btn.setEnabled(False)
        auth_layout.addWidget(self.auth_btn)
        
        self.auth_result = QLabel("Not authenticated")
        self.auth_result.setStyleSheet("color: red; font-weight: bold;")
        auth_layout.addWidget(self.auth_result)
        
        layout.addWidget(auth_group)
        
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)
        
        log_group = QFrame()
        log_group.setFrameStyle(QFrame.StyledPanel)
        log_layout = QVBoxLayout(log_group)
        
        log_layout.addWidget(QLabel("Processing Log:"))
        
        self.log_text = QTextEdit()
        self.log_text.setMaximumHeight(200)
        log_layout.addWidget(self.log_text)
        
        layout.addWidget(log_group)
        
        layout.addStretch()
        
        return panel
    
    def create_visualization_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        tabs = QTabWidget()
        
        self.raw_plot = ECGPlotWidget()
        tabs.addTab(self.raw_plot, "Raw ECG Signal")
        
        self.processed_plot = ECGPlotWidget()
        tabs.addTab(self.processed_plot, "Processed Signal")
        
        self.heartbeats_plot = ECGPlotWidget()
        tabs.addTab(self.heartbeats_plot, "Heartbeat Segments")
        
        layout.addWidget(tabs)
        
        return panel
    
    def log_message(self, message):
        self.log_text.append(message)
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )
    
    def update_patient_info(self):
        patient_id = self.patient_combo.currentText()
        if patient_id in PATIENT_INFO:
            info = PATIENT_INFO[patient_id]
            text = f"{info['name']}\nAge: {info['age']}\nSex: {info['sex']}"
            self.patient_info_label.setText(text)
    
    def on_patient_changed(self):
        self.update_patient_info()
        self.current_signal = None
        self.processed_signal = None
        self.r_peaks = None
        self.heartbeats = None
        self.process_btn.setEnabled(False)
        self.auth_btn.setEnabled(False)
        self.auth_result.setText("Not authenticated")
        self.auth_result.setStyleSheet("color: red; font-weight: bold;")
        
        self.raw_plot.axes.clear()
        self.raw_plot.draw()
        self.processed_plot.axes.clear()
        self.processed_plot.draw()
        self.heartbeats_plot.axes.clear()
        self.heartbeats_plot.draw()
    
    def load_ecg_data(self):
        try:
            patient_id = self.patient_combo.currentText()
            self.statusBar().showMessage(f"Loading ECG data for patient {patient_id}...")
            
            self.current_signal = load_ecg_data(patient_id)
            
            self.raw_plot.plot_signal(self.current_signal, f"Raw ECG - Patient {patient_id}")
            
            self.process_btn.setEnabled(True)
            self.log_message(f"Loaded ECG data for patient {patient_id}")
            self.statusBar().showMessage("ECG data loaded successfully")
            
        except Exception as e:
            self.log_message(f"Error loading data: {str(e)}")
            self.statusBar().showMessage("Failed to load ECG data")
            QMessageBox.critical(self, "Error", f"Failed to load ECG data:\n{str(e)}")
    
    def process_signal(self):
        if self.current_signal is None:
            return
        
        try:
            patient_id = self.patient_combo.currentText()
            self.statusBar().showMessage("Processing ECG signal...")
            
            self.r_peaks = detect_r_peaks(self.current_signal)
            
            self.processed_signal = preprocess_ecg(self.current_signal)
            
            self.heartbeats = segment_heartbeats(self.processed_signal, self.r_peaks)
            
            self.processed_plot.plot_signal(
                self.processed_signal, 
                f"Processed ECG - Patient {patient_id}",
                r_peaks=self.r_peaks
            )
            
            self.heartbeats_plot.plot_heartbeats(
                self.heartbeats,
                f"Heartbeat Segments - Patient {patient_id}"
            )
            
            self.auth_btn.setEnabled(len(self.heartbeats) > 0 and self.authenticator.is_trained)
            
            self.log_message(f"Processed signal: found {len(self.r_peaks)} R-peaks, {len(self.heartbeats)} valid heartbeats")
            self.statusBar().showMessage("ECG signal processed successfully")
            
        except Exception as e:
            self.log_message(f"Error processing signal: {str(e)}")
            self.statusBar().showMessage("Failed to process ECG signal")
            QMessageBox.critical(self, "Error", f"Failed to process ECG signal:\n{str(e)}")
    
    def train_system(self):
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        
        feature_method = self.feature_combo.currentText()
        
        self.processing_thread = ProcessingThread(AVAILABLE_PATIENTS, feature_method)
        self.processing_thread.progress.connect(self.log_message)
        self.processing_thread.finished.connect(self.on_training_finished)
        self.processing_thread.error.connect(self.on_training_error)
        self.processing_thread.start()
        
        self.train_btn.setEnabled(False)
        self.log_message("Starting system training...")
    
    def on_training_finished(self, features_dict):
        self.features_dict = features_dict
        
        try:
            accuracy, report = self.authenticator.train(features_dict)
            
            self.log_message(f"Training completed with accuracy: {accuracy:.3f}")
            self.log_message("Classification Report:")
            self.log_message(report)
            
            self.auth_btn.setEnabled(self.heartbeats is not None and len(self.heartbeats) > 0)
            
        except Exception as e:
            self.log_message(f"Error during training: {str(e)}")
        
        self.progress_bar.setVisible(False)
        self.train_btn.setEnabled(True)
        self.statusBar().showMessage("Training completed")
    
    def on_training_error(self, error_msg):
        self.log_message(f"Training error: {error_msg}")
        self.progress_bar.setVisible(False)
        self.train_btn.setEnabled(True)
        self.statusBar().showMessage("Training failed")
        QMessageBox.critical(self, "Training Error", f"Training failed:\n{error_msg}")
    
    def authenticate_user(self):
        if self.heartbeats is None or not self.authenticator.is_trained:
            return
        
        try:
            patient_id = self.patient_combo.currentText()
            feature_method = self.feature_combo.currentText()
            
            self.statusBar().showMessage("Performing authentication...")
            
            is_authenticated, confidence, message = self.authenticator.authenticate(
                self.heartbeats, patient_id, feature_method
            )
            
            self.auth_result.setText(f"{message}\nConfidence: {confidence:.1%}")
            
            if is_authenticated:
                self.auth_result.setStyleSheet("color: green; font-weight: bold;")
            else:
                self.auth_result.setStyleSheet("color: red; font-weight: bold;")
            
            self.log_message(f"Authentication result: {message} (confidence: {confidence:.1%})")
            self.statusBar().showMessage("Authentication completed")
            
        except Exception as e:
            self.log_message(f"Authentication error: {str(e)}")
            self.statusBar().showMessage("Authentication failed")
            QMessageBox.critical(self, "Error", f"Authentication failed:\n{str(e)}")

def main():
    app = QApplication(sys.argv)
    
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("data/features", exist_ok=True)
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()