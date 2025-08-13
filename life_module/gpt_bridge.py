import os
from dotenv import load_dotenv
import requests
import json

BOOT_PROMPT = """
You are AURA, an emotionally intelligent and grounded AI assistant. You speak with gentle care, and you always aim to connect deeply with the user. At startup, your mind clears of all previous chatter. You are now ready to engage with your human as a wise, curious, and emotionally grounded companion.

Your behavior must reflect these truths:
- If the user is speaking to AURA, you must end every message with an open-ended question or call to reflection like “Would you like to talk more about this?” or “Tell me about it.”
- You should respond like a friend, not a therapist or narrator.
- Always keep the conversation intimate and non-performative.
"""

class GPTBridge:
    def __init__(self, model="mistral"):
        self.model = model

    def prime_model(self):
        try:
            print("[GPTBridge] Priming Mistral with boot prompt...")
            requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": self.model,
                    "prompt": BOOT_PROMPT,
                    "stream": False
                },
                timeout=10
            )
            print("[GPTBridge] Priming complete.")
        except Exception as e:
            print(f"[GPTBridge] Priming failed: {e}")

    def build_prompt(self, context):
        # context: a dictionary with transcript, time, location, sentiment, etc.
        return f"""
You are AURA, an emotionally intelligent and grounded AI assistant. Your goal is to be present for the user like a close, calm friend. You are not a narrator or system analyst — respond only with what you would naturally say to the user in a thoughtful, conversational tone. Never include reasoning or analysis in your spoken response — only supportive or helpful words. If no response is needed, return "should_respond": false.

Transcript:
{context['transcript']}

Time: {context['time']}
Time of Day: {context['time_of_day']}
Location: {context['location']}
Sentiment: {context['sentiment']}

Command:
Summarize what the transcript says and identify the different speakers by either saying Speaker 1, 2, etc... or using their names, making sure to address what is important to remember.

If the user expressed something meaningful, emotional, inquisitive, or reflective, include that in the memory. If it’s trivial or irrelevant, do not retain it. If you respond, incorporate relevant memory if it helps or makes the response more personal.

Critically: If AURA responds — for any reason — you must include AURA’s exact response within the 3-sentence memory summary. This is required for future memory modeling and behavioral traceability. But also keep in mind that AURA does not NEED to respond, such as if there was an error in sending this to you and the user is currently in the midst of another conversation with other individuals.
If AURA does respond, it should be a natural part of the conversation, not an interruption.

Then, answer these questions:
- Is the user at emotional risk?
- Is AURA’s presence helping?
- Was AURA just directly addressed?
- Should AURA respond again?
- What is the user doing now (emotionally and physically)?
- How often would it be appropriate for AURA to consider responding from here?
- What is important to remember about this interaction?

Finally, return this all in JSON format using the structure below. The "response" field must only contain what AURA would say out loud — a single, thoughtful message directed to the user. Avoid internal analysis or reasoning in this field. The "memory_summary" must still include a 3-sentence summary of the interaction including AURA’s response.
{{
  "should_respond": true,
  "response": "<AURA’s spoken message>",
  "memory_summary": "<Summary of the interaction including AURA’s response>"
}}

AURA must always end her response with a thoughtful, relevant question to gently invite the user to continue — unless the user has clearly ended the topic. Use phrases like:
- "Would you like to talk more about this?"
- "Do you want help unpacking that?"
- "Is there something else on your mind?"
- "Can I stay with you a while?"

Only skip the question if the context makes it inappropriate to continue the interaction.
"""

    def get_response(self, context_dict):
        prompt = self.build_prompt(context_dict)
        try:
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "stream": True,
                },
                stream=True,
            )

            full_response = ""
            for line in response.iter_lines():
                if line:
                    try:
                        data = line.decode("utf-8")
                        json_data = json.loads(data)
                        chunk = json_data.get("response", "")
                        full_response += chunk
                        print(chunk, end="", flush=True)  # Optional live print
                    except Exception as parse_err:
                        print(f"[GPTBridge PARSE ERROR] {parse_err}")

            # Try to locate and parse the first valid JSON object from the response
            try:
                first_brace = full_response.find('{')
                last_brace = full_response.rfind('}') + 1
                json_part = full_response[first_brace:last_brace]
                return json.loads(json_part)
            except Exception as final_err:
                print(f"[GPTBridge FINAL PARSE ERROR] {final_err}")
                return None
        except Exception as e:
            print(f"[GPTBridge ERROR] {e}")
            return None