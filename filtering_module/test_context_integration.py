# filtering_module/test_context_integration.py

import time
from transcript_manager import TranscriptManager
from context_analysis import ContextAnalyzer

def main():
    # Create an instance of TranscriptManager.
    transcript_manager = TranscriptManager(
        buffer_size=5,
        max_chunk_size=300,
        context_window_size=3,
        log_file="transcript_log.json"
    )
    
    # Create an instance of ContextAnalyzer.
    # Using extractive summarization (e.g., LSA) with 2 sentences per summary.
    context_analyzer = ContextAnalyzer(sentence_count=2)

    # Simulate incoming transcript chunks.
    simulated_transcripts = [
        "My name is Mathis and I drive a red car.",
        "I work in the junk removal industry in Olympia, WA.",
        "My favorite pizza is pepperoni.",
        "I recently got a promotion at work.",
        "I enjoy outdoor activities during the weekends.",
        "I'm planning to upgrade my vehicle soon."
    ]

    print("Adding simulated transcript data...")
    for text in simulated_transcripts:
        print(f"Adding: {text}")
        transcript_manager.add_to_buffer(text)
        time.sleep(0.5)  # Simulate a delay between transcript chunks

    # Now, stream the processed chunks and aggregate every three for context analysis.
    aggregated_chunks = []
    print("\nStreaming processed transcript chunks and triggering context analysis every three chunks:")
    for chunk_data in transcript_manager.stream_transcripts():
        chunk_text = chunk_data.get("chunk", "")
        print("Chunk:", chunk_text)
        aggregated_chunks.append(chunk_text)
        if len(aggregated_chunks) >= 3:
            # Aggregate the last three chunks into one text.
            aggregated_text = " ".join(aggregated_chunks)
            analysis_result = context_analyzer.analyze_chunk(aggregated_text)
            print("\nAggregated Transcript:", aggregated_text)
            print("Context Analysis Result:")
            print("  Original:", analysis_result["original"])
            print("  Summary:", analysis_result["summary"])
            print("  Sentiment:", analysis_result["sentiment"])
            print("-" * 60)
            # Clear the aggregated list for the next round.
            aggregated_chunks = []
            # For testing, you might break after one cycle:
            # break

if __name__ == "__main__":
    main()