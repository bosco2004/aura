# aura_gui/audio_device_selector.py

from PyQt5.QtWidgets import QDialog, QVBoxLayout, QLabel, QComboBox, QPushButton
import sounddevice as sd

class AudioDeviceSelector(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Select Audio Devices")
        self.selected_input = None
        self.selected_output = None

        layout = QVBoxLayout()
        self.input_label = QLabel("Select Input Device:")
        self.input_dropdown = QComboBox()
        self.output_label = QLabel("Select Output Device:")
        self.output_dropdown = QComboBox()
        self.confirm_button = QPushButton("Confirm Devices")

        layout.addWidget(self.input_label)
        layout.addWidget(self.input_dropdown)
        layout.addWidget(self.output_label)
        layout.addWidget(self.output_dropdown)
        layout.addWidget(self.confirm_button)
        self.setLayout(layout)

        self.populate_device_list()
        self.confirm_button.clicked.connect(self.confirm_devices)

    def populate_device_list(self):
        devices = sd.query_devices()
        for i, device in enumerate(devices):
            if device['max_input_channels'] > 0:
                self.input_dropdown.addItem(f"{device['name']} (Index: {i})", i)
            if device['max_output_channels'] > 0:
                self.output_dropdown.addItem(f"{device['name']} (Index: {i})", i)

    def confirm_devices(self):
        self.selected_input = self.input_dropdown.currentData()
        self.selected_output = self.output_dropdown.currentData()
        print(f"Selected Input Device Index: {self.selected_input}")
        print(f"Selected Output Device Index: {self.selected_output}")
        self.accept()