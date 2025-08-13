import queue
import sounddevice as sd
import numpy as np
from aura_gui.audio_device_selector import AudioDeviceSelector
from filtering_module.transcript_manager import TranscriptManager  # Importing TranscriptManager
from filtering_module.context_analysis import ContextAnalyzer  # Importing Context Analysis
from filtering_module.speaker_diarization import SpeakerTracker
from PyQt5.QtWidgets import QApplication
import threading
import whisperx
import torchaudio
import re  # Add at the top
from textblob import TextBlob


# Initialize whisperx model
import torch
device = "cpu"  # or "cuda" if you have GPU support
model = whisperx.load_model("base", device)

# Queue for audio data
audio_queue = queue.Queue()

# Initialize TranscriptManager, ContextAnalyzer, and SpeakerTracker
transcript_manager = TranscriptManager(chunk_size=150, buffer_limit=5000)
context_analyzer = ContextAnalyzer()
speaker_tracker = SpeakerTracker()

# Audio callback function
def audio_callback(indata, frames, time, status):
    if status:
        print(f"Audio input error: {status}")
    audio_queue.put(indata.copy())

# Function to process and transcribe audio
def process_audio(sample_rate):
    buffer = np.empty((0,), dtype=np.float32)
    sentence_buffer = ""
    sentence_count = 0

    while True:
        try:
            audio_data = audio_queue.get()
            audio_data = audio_data.flatten()
            speaker_label = speaker_tracker.identify_speaker(audio_data, sample_rate)

            buffer = np.append(buffer, audio_data)

            # Silent pause detection (approx. 500ms of silence)
            silence_threshold = 0.01
            if len(buffer) >= sample_rate // 2:
                peak_amplitude = np.max(np.abs(buffer))
                if peak_amplitude < silence_threshold:
                    print("🔇 Silent pause detected.")
                    continue

            if len(buffer) >= sample_rate:
                audio_tensor = torch.tensor(buffer, dtype=torch.float32).to(device)
                sample_rate_tensor = sample_rate

                result = model.transcribe(audio_tensor, sample_rate_tensor, batch_size=8)
                segments = result["segments"]
                transcript = " ".join(seg["text"] for seg in segments).strip()

                # Clean and format transcript
                cleaned = re.sub(r'\s+', ' ', transcript).strip()
                sentences = re.split(r'(?<=[.!?]) +', cleaned)
                formatted_sentences = [s.strip().capitalize() for s in sentences if s]
                raw_text = " ".join(formatted_sentences)
                corrected_text = str(TextBlob(raw_text).correct())
                formatted_text = corrected_text

                sentence_buffer += " " + formatted_text
                sentence_count += len([s for s in sentences if re.search(r'[.!?]$', s)])

                buffer = np.empty((0,), dtype=np.float32)

                if sentence_count >= 2:
                    final_transcript = f"{speaker_label}: {sentence_buffer.strip()}"
                    print("📜 Transcription:", final_transcript)
                    transcript_manager.add_to_buffer(final_transcript)
                    sentence_buffer = ""
                    sentence_count = 0

        except Exception as e:
            print(f"Error during transcription: {e}")

# Function to stream processed chunks and analyze them
def stream_chunks():
    for chunk in transcript_manager.stream_transcripts():
        print(f"🔹 Streamed Chunk: {chunk}")

        # Analyze the chunk using ContextAnalyzer
        analysis_result = context_analyzer.analyze_chunk(chunk)

        # Print context analysis results
        print(f"🔍 Context Analysis: {analysis_result}")

# Main function
def main():
    try:
        # Initialize and show the audio device selector
        app = QApplication([])
        selector = AudioDeviceSelector()
        selector.show()
        app.exec_()  # Wait for the user to confirm device selection

        # Get the selected input device index
        input_device_index = selector.selected_input

        if input_device_index is None:
            print("No input device selected. Exiting...")
            return

        print(f"🎤 Using Input Device Index: {input_device_index}")

        # Audio stream configuration
        sample_rate = 16000
        channels = 1

        # Verify input device in `sounddevice`
        print(f"🔎 Verifying device index in sounddevice: {input_device_index}")
        devices = sd.query_devices()
        print("🎧 Available Devices:")
        for i, device in enumerate(devices):
            print(f"Index {i}: {device['name']}")
        print("🚀 Starting transcription...")

        # Start audio processing and chunk streaming in separate threads
        process_thread = threading.Thread(target=process_audio, args=(sample_rate,))
        stream_thread = threading.Thread(target=stream_chunks)

        process_thread.start()
        stream_thread.start()

        process_thread.join()
        stream_thread.join()

    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()