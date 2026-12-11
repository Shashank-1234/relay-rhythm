"""Dated provider rate manifest (USD per 1M tokens, paid Standard tier).

Source: Gemini API pricing/models/tokens pages, read 2026-12-11
(ai.google.dev/gemini-api/docs/* redirected to aistudio.google.com/docs/*).
Parts of the pricing page were read via a summarizer, so rows are marked
`verified=False` until confirmed against an actual billed usage record.
This is an application estimate, not a provider billing guarantee.
"""

RATES_AS_OF = "2026-12-11"
SOURCE = "https://ai.google.dev/gemini-api/docs/pricing (redirects to aistudio.google.com/docs/pricing)"

# Conservative audio token rate: the tokens page says 32 tokens/s; some
# pricing footnotes say 25 tokens/s. Reservations use the higher figure.
AUDIO_TOKENS_PER_SECOND = 32

RATES = {
    "gemini-4-live": {"in_text": 0.75, "in_audio": 3.00, "out_text": 4.50, "out_audio": 12.00, "verified": False},
    "gemini-3.8-live": {"in_text": 0.75, "in_audio": 3.00, "out_text": 4.50, "out_audio": 12.00, "verified": False},
    "gemini-2.5-flash-native-audio-preview-12-2025": {"in_text": 0.50, "in_audio": 3.00, "out_text": 2.00,
                                                      "out_audio": 12.00, "verified": False},
    "gemini-3.8-flash": {"in_text": 0.75, "in_audio": 0.75, "out_text": 3.75, "out_audio": None, "verified": False},
    "gemini-3.5-flash-lite": {"in_text": 0.30, "in_audio": 0.30, "out_text": 2.50, "out_audio": None, "verified": False},
}


def cost_usd(model: str, in_text=0, in_audio=0, out_text=0, out_audio=0) -> float:
    r = RATES[model]
    total = in_text * r["in_text"] + in_audio * r["in_audio"] + out_text * r["out_text"]
    if out_audio:
        if r["out_audio"] is None:
            raise ValueError(f"{model} has no audio output rate")
        total += out_audio * r["out_audio"]
    return total / 1e6
