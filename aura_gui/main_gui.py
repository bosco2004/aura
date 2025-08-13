import os
import sys
import queue
import threading
import numpy as np
import sounddevice as sd
import whisper
from datetime import datetime
import whisperx
import torch
import soundfile as sf
import tempfile

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QVBoxLayout, QHBoxLayout,
    QPushButton, QTextEdit, QWidget, QMessageBox, QDialog
)
from PyQt5.QtCore import QThread, pyqtSignal

# Adjust sys.path so that modules in filtering_module can be imported.
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Import modules from your project:
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from aura_gui.audio_device_selector import AudioDeviceSelector
from filtering_module.context_analysis import ContextAnalyzer  # Ensure this is correct
from filtering_module.environment_awareness import EnvironmentAwareness
from filtering_module.speaker_diarization import SpeakerTracker
from filtering_module.ai_flow_filter import FlowStateController
import filtering_module.context_analysis
print("[DEBUG] Using context_analysis.py from:", filtering_module.context_analysis.__file__)

# Load the Whisper model (this may print warnings)
model = whisper.load_model("base")

# Global queue for audio data
audio_queue = queue.Queue()


class TranscriptionThread(QThread):
    transcription_signal = pyqtSignal(str)

    def __init__(self, input_device_index, sample_rate=16000, parent=None):
        super().__init__(parent)
        self.input_device_index = input_device_index
        self.sample_rate = sample_rate
        self.running = True
        self.buffer = np.empty((0,), dtype=np.float32)
        self.context_analyzer = ContextAnalyzer()
        self.speaker_tracker = SpeakerTracker()
        self.flow_controller = FlowStateController()
        self.transcripts_collected = []
        self.transcripts_per_summary = 3

    def run(self):
        def audio_callback(indata, frames, time_info, status):
            if status:
                print(f"[AudioCallback] Input error: {status}")
            audio_queue.put(indata.copy())

        try:
            with sd.InputStream(
                device=self.input_device_index,
                samplerate=self.sample_rate,
                channels=1,
                callback=audio_callback,
            ):
                print("[TranscriptionThread] Listening...")
                while self.running:
                    audio_data = audio_queue.get()
                    self.buffer = np.append(self.buffer, audio_data.flatten())
                    if len(self.buffer) >= self.sample_rate * 5:
                        self.process_transcription_chunk()
        except Exception as e:
            print(f"[TranscriptionThread] Error in audio stream: {e}")

    def process_transcription_chunk(self):
        if not self.buffer.any():
            return

        try:
            # Save audio chunk to a temporary WAV file
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpfile:
                sf.write(tmpfile.name, self.buffer, self.sample_rate)
                audio_path = tmpfile.name

            # Load WhisperX model (initialize once if possible)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = whisperx.load_model("base", device)

            # Transcribe audio
            result = model.transcribe(audio_path)

            # Optional: Load alignment model and align words
            align_model, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
            result = whisperx.align(result["segments"], align_model, metadata, audio_path, device)

            # Output text
            transcribed_text = result["text"]
            self.transcription_signal.emit(transcribed_text)
            self.buffer = np.empty((0,), dtype=np.float32)
        except Exception as e:
            print(f"[TranscriptionThread] Error during transcription: {e}")

    def flush_on_stop(self):
        if len(self.buffer) >= self.sample_rate:
            self.process_transcription_chunk()
        if self.transcripts_collected:
            aggregated_text = " ".join(self.transcripts_collected)
            summary = self.context_analyzer.summarize_text(aggregated_text, num_sentences=self.transcripts_per_summary)
            key_phrases = self.context_analyzer.extract_key_phrases(aggregated_text)
            sentiment = self.context_analyzer.analyze_sentiment(aggregated_text)
            context_display = (
                "\n[Final Context Analysis]\n"
                f"Summary: {summary}\n"
                f"Key Phrases: {', '.join(key_phrases) if key_phrases else 'None'}\n"
                f"Sentiment: Polarity {sentiment.get('polarity', 0)}, Subjectivity {sentiment.get('subjectivity', 0)}\n"
                "-------------------------------------------\n"
            )
            self.transcription_signal.emit(context_display)
            self.transcripts_collected = []

    def stop(self):
        self.running = False
        self.flush_on_stop()
        self.quit()
        self.wait()


class MainGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Aura - Real-Time Transcription & Context Analysis")
        self.setGeometry(100, 100, 700, 500)
        self.central_widget = QWidget()
        self.layout = QVBoxLayout()

        # Show the audio device selector modally
        self.audio_selector = AudioDeviceSelector()
        # Since AudioDeviceSelector is a QWidget, we convert it into a modal QDialog-like behavior:
        self.audio_selector.setWindowModality(1)  # Qt.ApplicationModal (or use QDialog)
        self.audio_selector.exec_()  # Now this waits for device confirmation

        self.input_device_index = self.audio_selector.selected_input
        if self.input_device_index is None:
            QMessageBox.warning(self, "Error", "No input device selected. Exiting application.")
            self.close()
            return

        # Display selected device information
        self.layout.addWidget(QPushButton(f"Selected Input Device Index: {self.input_device_index}"))

        # Buttons: Start, Stop, and End Application (only one button for ending)
        button_layout = QHBoxLayout()
        self.start_button = QPushButton("Start Transcription")
        self.stop_button = QPushButton("Stop Transcription")
        self.end_button = QPushButton("End Application")
        self.stop_button.setEnabled(False)
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)
        button_layout.addWidget(self.end_button)
        self.layout.addLayout(button_layout)

        # Text display for transcription and context analysis
        self.text_display = QTextEdit()
        self.text_display.setReadOnly(True)
        self.layout.addWidget(self.text_display)

        # Separate display for AURA's responses
        self.aura_response_display = QTextEdit()
        self.aura_response_display.setReadOnly(True)
        self.aura_response_display.setStyleSheet("color: #336699; font-weight: bold;")
        self.layout.addWidget(self.aura_response_display)

        self.central_widget.setLayout(self.layout)
        self.setCentralWidget(self.central_widget)

        # Connect buttons to methods
        self.start_button.clicked.connect(self.start_transcription)
        self.stop_button.clicked.connect(self.stop_transcription)
        self.end_button.clicked.connect(self.close_application)

        self.environment = EnvironmentAwareness()
        self.worker = None

    def start_transcription(self):
        print("[DEBUG] Start transcription triggered.")
        if self.input_device_index is None:
            self.text_display.append("No input device selected. Please restart to select a device.")
            return

        try:
            print("[DEBUG] Getting environment snapshot...")
            snapshot = self.environment.get_environment_snapshot()
            print("[DEBUG] Snapshot received:", snapshot)
            self.text_display.append(
                f"[Environment Snapshot]\n"
                f"Time: {snapshot.get('timestamp', 'Unknown')} ({snapshot.get('time_of_day', 'Unknown')})\n"
                f"Location: {snapshot['geo_location'].get('city', 'Unknown')}, "
                f"{snapshot['geo_location'].get('region', '')} "
                f"({snapshot['geo_location'].get('country', '')})\n"
                f"-------------------------------------------"
            )
        except Exception as e:
            print(f"[ERROR] Environment snapshot failed: {e}")
            QMessageBox.critical(self, "Environment Error", str(e))
            return

        # Prime AURA (GPTBridge) before starting transcription thread
        from life_module.gpt_bridge import GPTBridge
        gpt = GPTBridge()
        # Priming context for Mistral (AURA)
        priming_context = {
            "transcript": "AURA booting. This is a priming sequence to calibrate your tone and presence. The user is not speaking to you directly yet.",
            "time": snapshot["timestamp"],
            "time_of_day": snapshot["time_of_day"],
            "location": f"{snapshot['geo_location']['city']}, {snapshot['geo_location']['region']}",
            "sentiment": "Neutral"
        }
        import re, json
        try:
            response_chunks = []
            for chunk in gpt.get_response(priming_context):
                response_chunks.append(chunk)
            full_response = "".join(response_chunks).strip()

            # Extract the final JSON object from the string, ignoring extra text
            json_start = full_response.find('{')
            json_end = full_response.rfind('}') + 1
            if json_start == -1 or json_end == -1:
                raise ValueError("No valid JSON object found in response.")

            parsed = json.loads(full_response[json_start:json_end])
            if parsed.get("should_respond", False):
                aura_intro = parsed.get("response", "").strip()
                self.text_display.append("[AURA Boot] AURA activated.")
                self.aura_response_display.append(aura_intro)
            else:
                self.text_display.append("[AURA Boot] AURA activated, but no intro message provided.")
        except Exception as e:
            self.text_display.append(f"[AURA Boot ERROR] {e}")

        try:
            print("[DEBUG] Initializing TranscriptionThread...")
            self.worker = TranscriptionThread(self.input_device_index)
            self.worker.env_snapshot = snapshot
            self.worker.transcription_signal.connect(self.on_new_transcript)
            self.worker.start()
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            print("[DEBUG] Transcription thread started.")
        except Exception as e:
            print(f"[ERROR] Failed to start transcription thread: {e}")
            QMessageBox.critical(self, "Thread Error", str(e))

    def stop_transcription(self):
        if self.worker:
            self.worker.stop()
            self.worker = None
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)

    def on_new_transcript(self, text):
        if text.startswith("AURA:"):
            self.aura_response_display.append(text.replace("AURA:", "").strip())
        elif text.startswith("[AURA STREAM]"):
            stripped = text.replace("[AURA STREAM]", "").strip()
            cursor = self.aura_response_display.textCursor()
            cursor.movePosition(cursor.End)
            cursor.insertText(stripped)
            self.aura_response_display.setTextCursor(cursor)
        else:
            self.text_display.append(text)

    def close_application(self):
        print("Closing application...")
        if self.worker:
            self.worker.stop()
        self.close()
        QApplication.instance().quit()


def main():
    app = QApplication(sys.argv)
    gui = MainGUI()
    gui.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    # Debug test to verify ContextAnalyzer methods
    print("\n[DEBUG TEST] Verifying ContextAnalyzer methods:")
    test_analyzer = ContextAnalyzer()
    if hasattr(test_analyzer, 'summarize_text'):
        print("[PASS] summarize_text exists.")
    else:
        print("[FAIL] summarize_text missing.")

    if hasattr(test_analyzer, 'extract_key_phrases'):
        print("[PASS] extract_key_phrases exists.")
    else:
        print("[FAIL] extract_key_phrases missing.")

    if hasattr(test_analyzer, 'analyze_sentiment'):
        print("[PASS] analyze_sentiment exists.")
    else:
        print("[FAIL] analyze_sentiment missing.")
    print("-------------------------------------------\n")
    main()


class EnvironmentAwareness:
    def get_environment_snapshot(self):
        """
        Returns a dictionary with time and basic system/location information.
        """
        time_of_day = self.get_time_of_day()
        print(f"[DEBUG] Time of day returned: {time_of_day}")
        return {
            "timestamp": self.get_current_time(),
            "location_info": self.get_basic_location_info(),
            "geo_location": self.get_geo_location(),
        "time_of_day": time_of_day
        }

    def get_time_of_day(self):
        """
        Returns the current time of day category.
        """
        hour = datetime.now().hour
        print(f"[DEBUG] Hour detected: {hour}")
        if 5 <= hour < 12:
            return "morning"
        elif 12 <= hour < 17:
            return "afternoon"
        elif 17 <= hour < 23:
            return "evening"
        else:
            return "night"