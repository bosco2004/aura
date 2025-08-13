import time
from .mistral_flow_filter import MistralFlowFilter  # Add this at the top

class FlowStateController:
    def __init__(self):
        self.last_gpt_trigger_index = 0
        self.last_user_address_index = 0
        self.transcript_buffer = []
        self.last_check_time = time.time()
        self.response_cooldown = 20  # Default fallback
        self.is_conversational = False
        self.last_sentiment = None
        self.last_speaker = None
        self.in_silence = False
        self.experience_context = "default"
        self.last_hourly_check = time.time()

    def add_transcript(self, index, speaker, text, sentiment=None):
        self.transcript_buffer.append((index, speaker, text, sentiment))
        self.last_speaker = speaker

        if "aura" in text.lower():
            self.last_user_address_index = index

        if "?" in text or (sentiment and sentiment.lower() in ["fear", "sadness", "frustration"]):
            self.is_conversational = True

        if speaker == "User" and sentiment:
            self.last_sentiment = sentiment.lower()

    def set_experience_context(self, context_label):
        """
        Adjusts GPT trigger pacing dynamically based on current experience context.
        """
        self.experience_context = context_label

        context_map = {
            "sleeping": 999999,
            "watching_movie": 100,
            "driving": 20,
            "passive_conversation": 50,
            "active_conversation": 5,
            "direct_address": 3,
            "default": 20
        }
        self.response_cooldown = context_map.get(context_label, 20)

    def reset_buffer(self):
        self.transcript_buffer.clear()
        self.is_conversational = False

    def should_trigger_gpt(self, current_index):
        """
        Delegates the decision of whether to trigger GPT to MistralFlowFilter.
        """
        try:
            recent_transcript = [t[2] for t in self.transcript_buffer[-5:]]
            speaker_tags = [t[1] for t in self.transcript_buffer[-5:]]
            sentiments = [t[3] for t in self.transcript_buffer[-5:]]

            context_package = {
                "transcript": recent_transcript,
                "speakers": speaker_tags,
                "sentiments": sentiments,
                "time": time.time(),
                "context": self.experience_context
            }

            result = MistralFlowFilter.judge(context_package)
            return result.get("should_respond", False)

        except Exception as e:
            print(f"[FlowStateController ERROR] Failed to query MistralFlowFilter: {e}")
            return False

    def confirm_gpt_trigger(self, current_index):
        self.last_gpt_trigger_index = current_index
        self.last_check_time = time.time()
        self.reset_buffer()

    def get_flow_state(self):
        return {
            "is_conversational": self.is_conversational,
            "in_silence": self.in_silence,
            "last_sentiment": self.last_sentiment,
            "last_speaker": self.last_speaker,
            "last_gpt_trigger_index": self.last_gpt_trigger_index,
            "last_user_address_index": self.last_user_address_index,
            "experience_context": self.experience_context,
            "response_cooldown": self.response_cooldown
        }
