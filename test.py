# test.py
import sys
import os

# Ensure the filtering_module package can be found (run this script from the project root)
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "")))

from filtering_module.context_analysis import ContextAnalyzer

def main():
    analyzer = ContextAnalyzer()
    # Example test chunks
    test_chunks = [
        "I need help understanding my loan terms, because I don't really know what to do. By the way, you have amazing red hair.",
        "This car has great mileage, but I don’t know much about its engine.",
        "Can you tell me the interest rate on this model?"
    ]
    for chunk in test_chunks:
        print(f"Analyzing chunk: {chunk}")
        result = analyzer.analyze_chunk(chunk)
        print(f"Analysis result: {result}")

if __name__ == "__main__":
    main()