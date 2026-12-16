"""call_guards.py - Indian phone calls ki real-life dikkaton ke guards.

1. normalize_indian_number  : 9650600406 / 09650600406 / +91 96506 00406 -> +919650600406
2. detect_language          : text ki script se Hindi/Tamil/Telugu/Malayalam/Kannada/English
3. TTSLanguageSwitcher      : LLM jis language me bole, Cartesia TTS ko usi language par switch karo
                              (warna Devanagari/Tamil text English voice-model se galat bolta hai)
4. AutomatedCallDetector    : voicemail / "number switched off" / IVR / call-screen pakadta hai,
                              taaki bot machine ko pitch na kare
5. IDLE_PROMPTS / GOODBYES  : LLM ke bina turant bolne wale chhote vaakya (silence, timeout)
"""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable

from pipecat.frames.frames import (
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TranscriptionFrame,
    TTSUpdateSettingsFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.transcriptions.language import Language


# ---------------------------------------------------------------------------
# 1. Phone numbers
# ---------------------------------------------------------------------------
def normalize_indian_number(raw: str, default_country: str = "91") -> str:
    """Kisi bhi common Indian format ko E.164 (+91XXXXXXXXXX) banao. Galat ho toh ValueError."""
    text = str(raw or "").strip()
    has_plus = text.startswith("+")
    digits = re.sub(r"\D", "", text)
    if digits.startswith("00"):  # 0091...
        digits, has_plus = digits[2:], True

    if not digits:
        raise ValueError("phone number khali hai")

    if has_plus:
        national_ok = 8 <= len(digits) <= 15
        if not national_ok:
            raise ValueError(f"phone number ki length galat hai: {raw}")
        if digits.startswith(default_country) and len(digits) != 12:
            raise ValueError(f"Indian number 10 digit ka hona chahiye: {raw}")
        return f"+{digits}"

    if len(digits) == 10:
        number = f"{default_country}{digits}"
    elif len(digits) == 11 and digits.startswith("0"):
        number = f"{default_country}{digits[1:]}"
    elif len(digits) == 12 and digits.startswith(default_country):
        number = digits
    else:
        raise ValueError(f"phone number samajh nahi aaya: {raw}")

    # Indian mobile 6-9 se shuru hota hai (landline 1-5 bhi chalega, par warn nahi karte)
    if number[2] in "01":
        raise ValueError(f"Indian number 0/1 se shuru nahi ho sakta: {raw}")
    return f"+{number}"


# ---------------------------------------------------------------------------
# 2. Language detection (script se)
# ---------------------------------------------------------------------------
_SCRIPTS = {
    "hi": (0x0900, 0x097F),  # Devanagari
    "ta": (0x0B80, 0x0BFF),
    "te": (0x0C00, 0x0C7F),
    "kn": (0x0C80, 0x0CFF),
    "ml": (0x0D00, 0x0D7F),
}
# LLM kabhi Hindi ko Roman me likh de toh bhi Hindi voice use ho
_ROMAN_HINDI = {
    "kya", "aap", "aapko", "aapke", "hai", "hain", "haan", "nahi", "nahin", "ji", "kal", "aaj",
    "mein", "main", "ko", "ka", "ki", "ke", "se", "kar", "karna", "kijiye", "bataiye", "theek",
    "achha", "accha", "bilkul", "dhanyavaad", "shukriya", "namaste", "samay", "baje", "abhi",
}

LANGUAGE_ENUM = {
    "en": Language.EN,
    "hi": Language.HI,
    "ta": Language.TA,
    "te": Language.TE,
    "kn": Language.KN,
    "ml": Language.ML,
}


def count_letters(text: str) -> int:
    return sum(1 for ch in text if ch.isalpha())


def detect_language(text: str) -> str | None:
    """'hi' / 'ta' / 'te' / 'kn' / 'ml' / 'en' ya None (agar letters hi nahi)."""
    counts = dict.fromkeys(_SCRIPTS, 0)
    latin = 0
    for ch in text:
        if not ch.isalpha():
            continue
        code = ord(ch)
        for lang, (lo, hi) in _SCRIPTS.items():
            if lo <= code <= hi:
                counts[lang] += 1
                break
        else:
            latin += 1

    total = latin + sum(counts.values())
    if total == 0:
        return None

    best_lang, best_count = max(counts.items(), key=lambda kv: kv[1])
    if best_count and best_count >= 0.3 * total:
        return best_lang

    words = re.findall(r"[a-zA-Z]+", text.lower())
    if len(words) >= 5 and sum(w in _ROMAN_HINDI for w in words) >= max(2, int(0.25 * len(words))):
        return "hi"
    return "en"


# ---------------------------------------------------------------------------
# 3. TTS language switcher
# ---------------------------------------------------------------------------
class TTSLanguageSwitcher(FrameProcessor):
    """LLM aur TTS ke beech baithta hai.

    Har LLM jawab ke shuruaati ~8 letters padh kar language tay karta hai (prompt ke hisaab se
    ek turn = ek language) aur zarurat ho toh TTS settings update karke text aage bhejta hai.
    """

    def __init__(self, tts_settings_cls, *, initial: str = "en", min_letters: int = 8, on_event=None):
        super().__init__()
        self._settings_cls = tts_settings_cls
        self.current = initial
        self._min_letters = min_letters
        self._on_event = on_event or (lambda *a, **k: None)
        self._reset()

    def _reset(self):
        self._decided = False
        self._buffer: list[Frame] = []
        self._text = ""

    async def _decide_and_flush(self, direction: FrameDirection):
        self._decided = True
        lang = detect_language(self._text)
        if lang and lang != self.current:
            self._on_event("tts_language_switch", previous=self.current, new=lang, sample=self._text[:80])
            self.current = lang
            await self.push_frame(
                TTSUpdateSettingsFrame(delta=self._settings_cls(language=LANGUAGE_ENUM[lang])),
                direction,
            )
        for buffered in self._buffer:
            await self.push_frame(buffered, direction)
        self._buffer = []

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMFullResponseStartFrame):
            self._reset()
            await self.push_frame(frame, direction)
        elif isinstance(frame, LLMTextFrame) and not self._decided:
            self._buffer.append(frame)
            self._text += frame.text or ""
            if count_letters(self._text) >= self._min_letters:
                await self._decide_and_flush(direction)
        elif isinstance(frame, LLMFullResponseEndFrame):
            if not self._decided and self._buffer:
                await self._decide_and_flush(direction)
            await self.push_frame(frame, direction)
        elif isinstance(frame, InterruptionFrame):
            self._reset()
            await self.push_frame(frame, direction)
        else:
            await self.push_frame(frame, direction)


# ---------------------------------------------------------------------------
# 4. Voicemail / IVR / call-screen detector
# ---------------------------------------------------------------------------
# Sirf pakke machine-wale phrases. "not available" jaisa generic kuch nahi: "wo abhi available
# nahi hai" ek asli insaan (spouse) bhi bolta hai aur wo machine nahi hai.
_AUTOMATED_PATTERNS = [
    r"leave (a|your) (message|voice ?mail)",
    r"after the (beep|tone)",
    r"\bvoice ?mail\b",
    r"(number|person|subscriber) you (have|are|had) (dialed|dialled|dialing|calling|trying)",
    r"(switched|turned) off",
    r"(out of|outside) (the )?(coverage|network|service) area",
    r"(is|are) (currently )?not reachable",
    r"your call (is|has been) (being )?(forwarded|recorded)",
    r"call (screening|screen)",
    r"(state|record) your name",
    r"\bpress (one|two|three|\d)\b",
    r"आपके द्वारा डायल",
    r"स्विच ऑफ",
    r"पहुंच से बाहर|पहुँच से बाहर",
    r"कवरेज (क्षेत्र|एरिया)",
    r"बीप (की|के) (आवाज़|आवाज|बाद)",
    r"संदेश छोड़",
    r"वॉइस ?मेल|वॉयस ?मेल",
    r"(दबाएं|दबाइए|दबाये)",
    r"aapke dwara dial",
    r"beep ke baad",
]
_AUTOMATED_RE = re.compile("|".join(_AUTOMATED_PATTERNS), re.IGNORECASE)


class AutomatedCallDetector(FrameProcessor):
    """STT ke baad baitha hai. Shuruaati user-transcripts me machine jaisa phrase mile toh
    transcript rok leta hai (LLM jawab na de) aur on_detected callback chalata hai.
    """

    def __init__(
        self,
        on_detected: Callable[[str, str], Awaitable[None]],
        *,
        check_first_n: int = 4,
    ):
        super().__init__()
        self._on_detected = on_detected
        self._check_first_n = check_first_n
        self._seen = 0
        self._fired = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, TranscriptionFrame) and not self._fired and self._seen < self._check_first_n:
            self._seen += 1
            text = (frame.text or "").strip()
            match = _AUTOMATED_RE.search(text)
            if match:
                self._fired = True
                await self._on_detected(match.group(0), text)
                return  # LLM tak mat jaane do

        await self.push_frame(frame, direction)


# ---------------------------------------------------------------------------
# 5. LLM ke bina bole jaane wale vaakya
# ---------------------------------------------------------------------------
IDLE_PROMPTS = {
    "en": "Hello, can you hear me?",
    "hi": "हैलो, क्या आप मुझे सुन पा रहे हैं?",
    "ta": "ஹலோ, என் குரல் கேட்கிறதா?",
    "te": "హలో, నా గొంతు వినిపిస్తోందా?",
    "ml": "ഹലോ, എന്റെ ശബ്ദം കേൾക്കാമോ?",
    "kn": "ಹಲೋ, ನನ್ನ ಧ್ವನಿ ಕೇಳಿಸುತ್ತಿದೆಯೇ?",
}
NO_RESPONSE_GOODBYES = {
    "en": "I'm not able to hear you clearly, so we'll try again a little later. Thank you, take care.",
    "hi": "आपकी आवाज़ साफ़ नहीं आ रही है, हम थोड़ी देर बाद दोबारा कॉल करेंगे। धन्यवाद, अपना ध्यान रखिए।",
    "ta": "உங்கள் குரல் தெளிவாகக் கேட்கவில்லை, கொஞ்ச நேரம் கழித்து மீண்டும் அழைக்கிறோம். நன்றி.",
    "te": "మీ గొంతు స్పష్టంగా వినిపించడం లేదు, కొద్దిసేపటి తర్వాత మళ్లీ కాల్ చేస్తాము. ధన్యవాదాలు.",
    "ml": "നിങ്ങളുടെ ശബ്ദം വ്യക്തമായി കേൾക്കുന്നില്ല, കുറച്ച് കഴിഞ്ഞ് വീണ്ടും വിളിക്കാം. നന്ദി.",
    "kn": "ನಿಮ್ಮ ಧ್ವನಿ ಸ್ಪಷ್ಟವಾಗಿ ಕೇಳಿಸುತ್ತಿಲ್ಲ, ಸ್ವಲ್ಪ ಸಮಯದ ನಂತರ ಮತ್ತೆ ಕರೆ ಮಾಡುತ್ತೇವೆ. ಧನ್ಯವಾದಗಳು.",
}
TIME_LIMIT_GOODBYES = {
    "en": "I'm sorry, I have to wrap up now. Our Care Guide will take it from here. Thank you, take care.",
    "hi": "माफ़ कीजिए, मुझे अब कॉल खत्म करनी होगी। आगे की बात Care Guide करेंगे। धन्यवाद, अपना ध्यान रखिए।",
    "ta": "மன்னிக்கவும், நான் இப்போது அழைப்பை முடிக்க வேண்டும். மற்றவற்றை Care Guide பார்த்துக்கொள்வார்கள். நன்றி.",
    "te": "క్షమించండి, ఇప్పుడు కాల్ ముగించాలి. మిగతా విషయాలు Care Guide చూసుకుంటారు. ధన్యవాదాలు.",
    "ml": "ക്ഷമിക്കണം, ഇപ്പോൾ കോൾ അവസാനിപ്പിക്കണം. ബാക്കി കാര്യങ്ങൾ Care Guide നോക്കും. നന്ദി.",
    "kn": "ಕ್ಷಮಿಸಿ, ಈಗ ಕರೆ ಮುಗಿಸಬೇಕು. ಉಳಿದದ್ದನ್ನು Care Guide ನೋಡಿಕೊಳ್ಳುತ್ತಾರೆ. ಧನ್ಯವಾದಗಳು.",
}