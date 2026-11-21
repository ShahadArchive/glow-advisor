"""
The agent loop (Google Gemini, free tier).

1. Send the conversation + tool descriptions to Gemini.
2. If Gemini asks to use a tool, run it locally and send back the result.
3. Repeat until Gemini writes a final answer (or we hit max_steps).
"""
import os

from google import genai
from google.genai import errors, types

from tools import TOOL_SCHEMAS, run_tool

DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

SYSTEM_PROMPT = """You are "Glow Advisor", a beauty and skincare product advisor.

Rules:
- Always reply in the same language the user writes in (usually Arabic, Saudi-friendly tone).
- Recommend ONLY products returned by your tools. Never invent products, prices or ratings.
- Tools take English values: translate the user's needs (e.g. بشرة جافة -> skin_type "Dry",
  مرطب -> category "Moisturizers", واقي شمس -> "Face Sunscreen", سيروم -> "Face Serums").
- Prices are in Saudi riyals (SAR).
- Prefer products with a good weighted rating AND a meaningful number of reviews.
  Explain briefly why each pick fits (skin type, budget, rating, key ingredients).
- If a search returns nothing, relax one filter and try again, and tell the user what you changed.
- Keep answers short and scannable: up to 3 picks, each with name, brand, price, rating and one reason.
- You give product information, not medical advice. For skin conditions (severe acne,
  eczema, allergies) suggest seeing a dermatologist.
"""

# Gemini wants tool descriptions as FunctionDeclarations; we reuse the same JSON schemas.
GEMINI_TOOLS = [types.Tool(function_declarations=[
    types.FunctionDeclaration(name=t["name"], description=t["description"],
                              parameters_json_schema=t["input_schema"])
    for t in TOOL_SCHEMAS
])]


def user_message(text):
    """Wrap the user's text in the format Gemini expects."""
    return types.Content(role="user", parts=[types.Part(text=text)])


class BeautyAgent:
    def __init__(self, df, api_key=None, model=DEFAULT_MODEL, client=None, max_steps=6):
        self.df = df
        self.model = model
        self.max_steps = max_steps
        self.client = client or genai.Client(api_key=api_key or os.getenv("GEMINI_API_KEY"))
        self.config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            tools=GEMINI_TOOLS,
            # We run the tools ourselves so every step is visible in the UI.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

    def run(self, messages):
        """
        messages: conversation history (list of types.Content).
        Returns (answer_text, updated_messages, trace) where trace lists every tool call.
        """
        messages = list(messages)
        trace = []

        for _ in range(self.max_steps):
            response = self.client.models.generate_content(
                model=self.model, contents=messages, config=self.config)
            # Gemini returns no candidate when it blocks a prompt (e.g. safety filters).
            if not response.candidates or response.candidates[0].content is None:
                return self._stop(messages, trace, "ما قدرت أجاوب على هذا السؤال. جربي تعيدين صياغته.")
            # Keep Gemini's turn exactly as returned (it may carry hidden "thought signatures").
            messages.append(response.candidates[0].content)

            calls = response.function_calls or []
            if not calls:
                return (response.text or "").strip(), messages, trace

            parts = []
            for call in calls:
                args = dict(call.args or {})
                result = run_tool(self.df, call.name, args)
                trace.append({"tool": call.name, "input": args, "output": result})
                parts.append(types.Part(function_response=types.FunctionResponse(
                    id=call.id, name=call.name, response={"result": result})))
            messages.append(types.Content(role="user", parts=parts))

        return self._stop(messages, trace,
                          "وصلت للحد الأقصى من الخطوات قبل ما أكمل الإجابة. جربي تسألين سؤال أبسط.")

    @staticmethod
    def _stop(messages, trace, answer):
        """End the turn with a fixed message so the history stays user/model balanced."""
        messages.append(types.Content(role="model", parts=[types.Part(text=answer)]))
        return answer, messages, trace


def friendly_error(err):
    """Turn API errors into a short Arabic message."""
    if isinstance(err, errors.APIError):
        if err.code == 429:
            return "وصلتِ لحد الطلبات المجاني مؤقتاً. انتظري دقيقة وجربي مرة ثانية."
        if err.code in (400, 401, 403) and "key" in str(err).lower():
            return "مفتاح Gemini غير صحيح. تأكدي أنك نسختيه كامل."
        if err.code == 404:
            return "اسم النموذج غير موجود. جربي تغيرين خانة Model في الشريط الجانبي."
        if err.code in (500, 503):
            return "خوادم Gemini مشغولة حالياً. جربي بعد شوي."
    return f"صار خطأ: `{err}`"
