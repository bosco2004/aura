# filtering_module/transcript_manager.py

import queue
import threading
import time
from datetime import datetime
import json

class TranscriptManager:
    def __init__(self, buffer_size=5, max_chunk_size=300, context_window_size=3, log_file="transcript_log.json"):
        """
        Manages transcript buffering, chunking, streaming, and metadata handling.
        
        :param buffer_size: (Reserved for future tuning.)
        :param max_chunk_size: Maximum number of characters per chunk.
        :param context_window_size: Maximum number of transcript chunks to include as context.
        :param log_file: File path for transcript logging.
        """
        self.buffer_size = buffer_size
        self.max_chunk_size = max_chunk_size
        self.context_window_size = context_window_size
        self.transcript_buffer = ""
        self.transcript_queue = queue.Queue()
        self.context_window = []  # stores the most recent chunks
        self.running = True
        self.log_file = log_file

    def add_to_buffer(self, new_text):
        """
        Adds new transcription text to the buffer.
        Ignores empty strings and any text that contains "1.5%".
        """
        if not new_text.strip():
            print("Received empty or invalid text, ignoring.")
            return

        if "1.5%" in new_text:
            print("Ignoring transcript containing unwanted text '1.5%'.")
            return

        # Append the new text to our transcript buffer
        self.transcript_buffer += " " + new_text.strip()

        # If the buffer reaches our max chunk size or ends in a period, we process it.
        if len(self.transcript_buffer) >= self.max_chunk_size or new_text.endswith("."):
            self.chunk_and_queue()

    def chunk_and_queue(self):
        """
        Splits the current transcript buffer into chunks based on sentence boundaries or max_chunk_size.
        Also constructs metadata including a context window that comprises the current transcript chunk
        plus the prior ones (up to context_window_size).
        """
        while len(self.transcript_buffer) > 0:
            # Look for the end of a sentence marker
            split_point = self.transcript_buffer.find(".") + 1
            if split_point <= 0 or split_point > self.max_chunk_size:
                split_point = min(len(self.transcript_buffer), self.max_chunk_size)
            
            chunk = self.transcript_buffer[:split_point].strip()
            self.transcript_buffer = self.transcript_buffer[split_point:].strip()
            
            # Ignore chunks that are too short (less than 10 characters)
            if len(chunk) < 10:
                continue

            # Build context: include previous chunks from the context window plus this current chunk
            current_context = self.context_window.copy() + [chunk]
            # If more than desired context, keep only the last 'context_window_size' entries
            if len(current_context) > self.context_window_size:
                current_context = current_context[-self.context_window_size:]

            chunk_data = {
                "chunk": chunk,
                "timestamp": datetime.now().isoformat(),
                "context": current_context
            }
            self.transcript_queue.put(chunk_data)

            # Update the context window by adding the new chunk
            self.context_window.append(chunk)
            if len(self.context_window) > self.context_window_size:
                self.context_window.pop(0)

    def stream_transcripts(self):
        """
        A generator that yields processed transcript chunks from the internal queue.
        """
        while self.running:
            if not self.transcript_queue.empty():
                chunk_data = self.transcript_queue.get()
                self.log_transcript(chunk_data)
                yield chunk_data
            time.sleep(0.1)

    def log_transcript(self, chunk_data):
        """
        Logs processed transcript chunks (with metadata) to a log file.
        """
        try:
            with open(self.log_file, "a") as log:
                log.write(json.dumps(chunk_data) + "\n")
        except Exception as e:
            print(f"Error logging transcript: {e}")

    def stop(self):
        """
        Stops the transcript manager.
        """
        self.running = False

# For testing this module independently:
if __name__ == "__main__":
    manager = TranscriptManager()

    def simulate_transcription():
        example_texts = [
            "This is the first sentence.",
            "Here's another interesting piece of the transcript.",
            "This is the final test sentence to evaluate the transcript manager.",
            "1.5% noise data",  # This should be ignored.
            "Extra data to test context accumulation."
        ]
        for text in example_texts:
            print(f"Adding: {text}")
            manager.add_to_buffer(text)
            time.sleep(1)
        manager.stop()

    threading.Thread(target=simulate_transcription).start()

    for chunk_data in manager.stream_transcripts():
        print(f"Processed Chunk: {chunk_data}")