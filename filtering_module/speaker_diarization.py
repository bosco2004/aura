from resemblyzer import VoiceEncoder, preprocess_wav
import numpy as np
import webrtcvad


class SpeakerTracker:
    def __init__(self, similarity_threshold=0.75, min_duration_sec=1.0):
        self.encoder = VoiceEncoder()
        self.known_speakers = []  # List of lists of embeddings per speaker
        self.speaker_labels = []
        self.similarity_threshold = similarity_threshold
        self.min_duration_sec = min_duration_sec
        self.prev_embedding = None
        self.transition_threshold = 0.3
        self.vad = webrtcvad.Vad(2)  # Aggressiveness mode: 0-3

    def _average_embedding(self, embeddings):
        return np.mean(embeddings, axis=0)

    def _is_speech(self, audio_chunk, sample_rate):
        pcm_data = (audio_chunk * 32767).astype(np.int16).tobytes()
        frame_duration_ms = 30
        frame_length = int(sample_rate * frame_duration_ms / 1000)
        if len(pcm_data) < frame_length * 2:
            return False
        return self.vad.is_speech(pcm_data[:frame_length * 2], sample_rate)

    def identify_speaker(self, audio_chunk, sample_rate):
        """
        Takes a numpy array audio_chunk (mono float32 PCM) and its sample rate,
        returns a speaker label such as "Speaker 1", "Speaker 2", etc.
        """
        if not isinstance(audio_chunk, np.ndarray) or audio_chunk.ndim != 1:
            raise ValueError("audio_chunk must be a 1D numpy array")

        if len(audio_chunk) < sample_rate * self.min_duration_sec:
            return "Unknown"  # too short to reliably identify

        if not self._is_speech(audio_chunk, sample_rate):
            return "Unknown"  # skip non-speech audio

        try:
            embedding = self.encoder.embed_utterance(audio_chunk)

            # Store for possible speaker transition detection
            self.prev_embedding = embedding

            if self.prev_embedding is not None:
                distance = 1 - np.inner(self.prev_embedding, embedding)
                if distance > self.transition_threshold:
                    print("[SpeakerTracker] Possible speaker transition detected.")

            if not self.known_speakers:
                self.known_speakers.append([embedding])
                label = "Speaker 1"
                self.speaker_labels.append(label)
                return label

            similarities = [
                np.inner(embedding, self._average_embedding(embeds))
                for embeds in self.known_speakers
            ]
            max_similarity = max(similarities)
            best_match_index = np.argmax(similarities)

            if max_similarity > self.similarity_threshold:
                # Update the matched speaker's embedding history
                self.known_speakers[best_match_index].append(embedding)
                return self.speaker_labels[best_match_index]
            else:
                label = f"Speaker {len(self.known_speakers) + 1}"
                self.known_speakers.append([embedding])
                self.speaker_labels.append(label)
                return label
        except Exception as e:
            print(f"[SpeakerTracker] Error identifying speaker: {e}")
            return "Unknown"

    def reset(self):
        """Resets all known speakers and their embeddings."""
        self.known_speakers.clear()
        self.speaker_labels.clear()
        self.prev_embedding = None
