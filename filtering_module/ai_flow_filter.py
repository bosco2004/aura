import json

class FlowStateController:
    def __init__(self):
        print("[FlowStateController] Initialized.")

    def should_respond(self, transcript):
        transcript_lower = transcript.lower()
        reasoning = ""
        response_required = False
        response_type = "none"
        confidence = 0.0

        if any(greet in transcript_lower for greet in ["hey aura", "hi aura", "hello aura", "aura?"]):
            response_required = True
            reasoning = "User greeted AURA directly."
            response_type = "greeting"
            confidence = 0.95
        elif "aura" in transcript_lower:
            response_required = True
            reasoning = "User mentioned AURA, suggesting they are seeking her input."
            response_type = "inquiry"
            confidence = 0.85
        elif "help" in transcript_lower:
            response_required = True
            reasoning = "User asked for help; AURA should provide support."
            response_type = "support"
            confidence = 0.9
        else:
            reasoning = "Transcript does not require AURA's involvement."
            response_required = False
            response_type = "none"
            confidence = 0.8

        return {
            "response_required": response_required,
            "reasoning": reasoning,
            "confidence": confidence,
            "response_type": response_type
        }