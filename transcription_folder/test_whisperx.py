import whisperx
import torchaudio
import os
from tkinter import filedialog
from dotenv import load_dotenv

load_dotenv()
hf_api_key = os.getenv("HUGGINGFACE_API_KEY")

# File picker to select audio file
file_path = filedialog.askopenfilename(filetypes=[("Audio files", "*.wav *.mp3")])

if not os.path.exists(file_path):
    raise FileNotFoundError(f"Test file {file_path} not found. Please provide a valid audio file.")

if file_path.endswith(".mp3"):
    print("Converting MP3 to WAV...")
    wav_path = "converted_audio.wav"
    waveform, sample_rate = torchaudio.load(file_path)
    torchaudio.save(wav_path, waveform, sample_rate)
    audio_path = wav_path
else:
    audio_path = file_path

# Load model
device = "cpu"  # Changed from "mps" because ctranslate2 does not support Apple Silicon MPS backend
model = whisperx.load_model("base", device, compute_type="float32")

# Transcribe
print("Transcribing with WhisperX...")
transcription = model.transcribe(audio_path)
print("\n--- Transcript ---")
print(transcription["segments"])

# Align with word timestamps
print("\nAligning word timestamps...")
alignment_model, metadata = whisperx.load_align_model(language_code=transcription["language"], device=device)
aligned_transcription = whisperx.align(transcription["segments"], alignment_model, metadata, audio_path, device)

print("\n--- Aligned Transcript ---")
def find_speaker_for_segment(start_time, end_time, speaker_segments):
    for segment in speaker_segments:
        # Check if the midpoint of the transcript segment lies within a speaker segment
        midpoint = (start_time + end_time) / 2
        if segment["start"] <= midpoint <= segment["end"]:
            return segment["speaker"]
    return "Unknown"

from pyannote.audio import Pipeline

try:
    print("\nRunning speaker diarization with pyannote.audio...")
    diarization_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.0",
        use_auth_token=hf_api_key
    )
    diarization = diarization_pipeline(audio_path)

    print("\n--- Speaker Segments ---")
    speaker_segments = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        print(f"{speaker} from {turn.start:.2f}s to {turn.end:.2f}s")
        speaker_segments.append({
            "start": turn.start,
            "end": turn.end,
            "speaker": speaker
        })

    for segment in aligned_transcription["segments"]:
        speaker = find_speaker_for_segment(segment["start"], segment["end"], speaker_segments)
        print(f"[{speaker}] {segment['text']} [{segment['start']:.2f}s - {segment['end']:.2f}s]")
except Exception as e:
    print("\n[INFO] Diarization failed:", str(e))