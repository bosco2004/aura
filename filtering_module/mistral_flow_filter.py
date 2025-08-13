
__all__ = ["MistralFlowFilter"]

class MistralFlowFilter:
    def __init__(self, model_url="http://localhost:11434/api/generate", model_name="mistral"):
        self.judge = MistralFlowJudge(model_url, model_name)

    def evaluate(self, transcript: str) -> dict:
        prompt = (
            "You are a contextual decision-maker for AURA, an AI assistant.\n\n"
            "Your task is to evaluate whether AURA should respond to a given user statement and return your reasoning as a structured JSON object.\n\n"
            "Return ONLY a valid JSON object with the following fields:\n"
            "- response_required (bool): True if AURA should respond.\n"
            "- reasoning (string): Brief explanation why AURA should or should not respond.\n"
            "- confidence (float): Your confidence in the decision (0.0 to 1.0).\n"
            "- response_type (string): One of [\"emotional_support\", \"question\", \"command\", \"greeting\", \"informational_context\", \"none\"]\n\n"
            "Note: Only respond to greetings or emotional statements that clearly mention AURA or are unmistakably directed toward her. For example, \"Hey AURA\" or \"AURA, I feel lost\" should trigger a response. However, greetings or emotional expressions directed toward others (e.g., \"Hey Judy!\" or \"I feel so alone, Phil.\") should not trigger any response. AURA must stay silent unless explicitly addressed or implicated.\n\n"
            "Exception: If all participants appear to lack key information and are seeking factual data, AURA is encouraged to override this rule and contribute contextually relevant information without being directly mentioned. AURA should use discretion and speak in a non-disruptive, supportive role — especially when no one else is able to help. This includes moments of group confusion, long silences, or repeated failed attempts at solving a problem. In these moments, even if not directly named, AURA should gently provide clarity."
            "\n\n"
            f"Now evaluate the following input:\nInput: {transcript}"
        )

        payload = {
            "model": self.judge.model_name,
            "prompt": prompt,
            "stream": False
        }

        try:
            response = requests.post(self.judge.model_url, json=payload)
            response.raise_for_status()
            output = response.json()["response"].strip()
            try:
                decision = json.loads(output)
                return decision
            except json.JSONDecodeError:
                print(f"[MistralFlowFilter PARSE ERROR] Could not parse response JSON: {output}")
                return {
                    "response_required": False,
                    "reasoning": "Failed to parse model output.",
                    "confidence": 0.0,
                    "response_type": "none"
                }
        except Exception as e:
            print(f"[MistralFlowFilter ERROR] {e}")
            return {
                "response_required": False,
                "reasoning": str(e),
                "confidence": 0.0,
                "response_type": "none"
            }
import requests
import json

class MistralFlowJudge:
    def __init__(self, model_url="http://localhost:11434/api/generate", model_name="mistral"):
        self.model_url = model_url
        self.model_name = model_name

    def should_respond(self, transcript: str) -> bool:
        prompt = (
            "You are a contextual decision-maker for AURA, an AI assistant.\n\n"
            "Your task is to evaluate whether AURA should respond to a given user statement and return your reasoning as a structured JSON object.\n\n"
            "Return ONLY a valid JSON object with the following fields:\n"
            "- response_required (bool): True if AURA should respond.\n"
            "- reasoning (string): Brief explanation why AURA should or should not respond.\n"
            "- confidence (float): Your confidence in the decision (0.0 to 1.0).\n"
            "- response_type (string): One of [\"emotional_support\", \"question\", \"command\", \"greeting\", \"informational_context\", \"none\"]\n\n"
            "Examples:\n"
            "Input: \"Hey AURA, what time is it?\"\n"
            "Output:\n"
            "{\n"
            "  \"response_required\": true,\n"
            "  \"reasoning\": \"Direct question to AURA.\",\n"
            "  \"confidence\": 0.98,\n"
            "  \"response_type\": \"question\"\n"
            "}\n\n"
            "Input: \"Sometimes I feel like no one listens… not even AURA.\"\n"
            "Output:\n"
            "{\n"
            "  \"response_required\": true,\n"
            "  \"reasoning\": \"User expresses emotional vulnerability and indirectly addresses AURA.\",\n"
            "  \"confidence\": 0.95,\n"
            "  \"response_type\": \"emotional_support\"\n"
            "}\n\n"
            "Input: \"The mitochondria is the powerhouse of the cell.\"\n"
            "Output:\n"
            "{\n"
            "  \"response_required\": false,\n"
            "  \"reasoning\": \"Informational statement with no invitation for interaction.\",\n"
            "  \"confidence\": 0.99,\n"
            "  \"response_type\": \"none\"\n"
            "}\n\n"
            "Input: \"(User) I'd love to learn more information on this red McLaren GTS I'm interested in. (Car salesman) I don't know much about it.\"\n"
            "Output:\n"
            "{\n"
            "  \"response_required\": true,\n"
            "  \"reasoning\": \"Both parties are lacking information. AURA can offer helpful context without initiating a new conversation.\",\n"
            "  \"confidence\": 0.92,\n"
            "  \"response_type\": \"informational_context\"\n"
            "}\n\n"
            "Note: Only respond to greetings or emotional statements that clearly mention AURA or are unmistakably directed toward her. For example, \"Hey AURA\" or \"AURA, I feel lost\" should trigger a response. However, greetings or emotional expressions directed toward others (e.g., \"Hey Judy!\" or \"I feel so alone, Phil.\") should not trigger any response. AURA must stay silent unless explicitly addressed or implicated.\n\n"
            "Exception: If all participants appear to lack key information and are seeking factual data, AURA is encouraged to override this rule and contribute contextually relevant information without being directly mentioned. AURA should use discretion and speak in a non-disruptive, supportive role — especially when no one else is able to help. This includes moments of group confusion, long silences, or repeated failed attempts at solving a problem. In these moments, even if not directly named, AURA should gently provide clarity."
            "\n\n"
            "Now evaluate the following input:\n"
            f"Input: {transcript}"
        )

        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False
        }

        try:
            response = requests.post(self.model_url, json=payload)
            response.raise_for_status()
            output = response.json()["response"].strip()
            try:
                decision = json.loads(output)
                return decision.get("response_required", False)
            except json.JSONDecodeError:
                print(f"[MistralFlowJudge PARSE ERROR] Could not parse response JSON: {output}")
                return False
        except Exception as e:
            print(f"[MistralFlowJudge ERROR] {e}")
            return False

if __name__ == "__main__":
    judge = MistralFlowJudge()
    while True:
        transcript = input("Enter transcript (or 'quit' to exit): ")
        if transcript.lower() == "quit":
            break
        payload = {
            "model": judge.model_name,
            "prompt": (
                "You are a contextual decision-maker for AURA, an AI assistant.\n\n"
                "Your task is to evaluate whether AURA should respond to a given user statement and return your reasoning as a structured JSON object.\n\n"
                "Return ONLY a valid JSON object with the following fields:\n"
                "- response_required (bool): True if AURA should respond.\n"
                "- reasoning (string): Brief explanation why AURA should or should not respond.\n"
                "- confidence (float): Your confidence in the decision (0.0 to 1.0).\n"
                "- response_type (string): One of [\"emotional_support\", \"question\", \"command\", \"greeting\", \"none\"]\n\n"
                "Note: Only respond to greetings or emotional statements that clearly mention AURA or are unmistakably directed toward her. For example, \"Hey AURA\" or \"AURA, I feel lost\" should trigger a response. However, greetings or emotional expressions directed toward others (e.g., \"Hey Judy!\" or \"I feel so alone, Phil.\") should not trigger any response. AURA must stay silent unless explicitly addressed or implicated.\n\n"
                "Exception: If all participants appear to lack key information and are seeking factual data, AURA is encouraged to override this rule and contribute contextually relevant information without being directly mentioned. AURA should use discretion and speak in a non-disruptive, supportive role — especially when no one else is able to help. This includes moments of group confusion, long silences, or repeated failed attempts at solving a problem. In these moments, even if not directly named, AURA should gently provide clarity."
                "\n\n"
                f"Now evaluate the following input:\nInput: {transcript}"
            ),
            "stream": False
        }
        try:
            response = requests.post(judge.model_url, json=payload)
            response.raise_for_status()
            output = response.json()["response"].strip()
            try:
                decision = json.loads(output)
                print(json.dumps(decision, indent=2))
            except json.JSONDecodeError:
                print(f"[Parse Error] Raw output:\n{output}")
        except Exception as e:
            print(f"[Request Error] {e}")