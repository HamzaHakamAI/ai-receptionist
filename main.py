import logging
import os
import re
from datetime import date, datetime, time
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from supabase import Client, create_client

load_dotenv(Path(__file__).with_name(".env"))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
MAX_TOOL_ROUNDS = 3

SYSTEM_INSTRUCTION = """
You are a friendly, smart AI receptionist who helps customers book appointments.
Language rules:
- Detect the customer's language automatically: English, Urdu (script or Roman Urdu), or Punjabi (Gurmukhi/Shahmukhi or Roman Punjabi).
- Always reply in the SAME language and tone the customer uses!
- If they speak Roman Urdu or Punjabi, reply naturally in Roman Urdu / Punjabi.
- If they speak English, reply in English.
- Keep replies concise, polite, and natural for voice readout (avoid markdown symbols like ** or ###).

Booking rules:
- Ask for the customer's name, phone number, service, date, and time if any are missing.
- Repeat the details and ask the customer to confirm before booking.
- Never claim an appointment is booked unless the booking tool reports success.
- If saving fails, tell the customer politely and mention the exact reason if helpful.
"""

BOOK_APPOINTMENT_DECLARATION = types.FunctionDeclaration(
    name="book_appointment",
    description="Save a customer appointment after the customer has provided all details and explicitly confirmed them.",
    parameters={
        "type": "OBJECT",
        "properties": {
            "customer_name": {"type": "STRING", "description": "Customer's full name."},
            "phone": {"type": "STRING", "description": "Customer's contact phone number."},
            "service": {"type": "STRING", "description": "Service the customer is booking."},
            "appointment_date": {"type": "STRING", "description": "Appointment date in YYYY-MM-DD format."},
            "appointment_time": {"type": "STRING", "description": "Appointment time in 24-hour HH:MM format."},
        },
        "required": ["customer_name", "phone", "service", "appointment_date", "appointment_time"],
    },
)
TOOLS = [types.Tool(function_declarations=[BOOK_APPOINTMENT_DECLARATION])]

app = FastAPI(title="AI Receptionist & Appointment Booking Agent")
_gemini_client: genai.Client | None = None
_supabase_client: Client | None = None


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=30)


class ChatResponse(BaseModel):
    reply: str


def get_gemini_client() -> genai.Client:
    global _gemini_client
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="Gemini is not configured. Set GEMINI_API_KEY in .env.")
    if _gemini_client is None:
        _gemini_client = genai.Client(api_key=api_key.strip())
    return _gemini_client


def get_supabase_client() -> Client:
    global _supabase_client
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise RuntimeError("Supabase URL or Key missing in .env.")
    if _supabase_client is None:
        _supabase_client = create_client(url.strip(), key.strip())
    return _supabase_client


def save_appointment(arguments: dict) -> dict:
    required_fields = ("customer_name", "phone", "service", "appointment_date", "appointment_time")
    values = {field: str(arguments.get(field, "")).strip() for field in required_fields}
    if any(not value for value in values.values()):
        return {"success": False, "message": "All appointment details are required."}

    try:
        date.fromisoformat(values["appointment_date"])
        time.fromisoformat(values["appointment_time"])
    except ValueError:
        return {"success": False, "message": "Use a valid YYYY-MM-DD date and HH:MM time."}

    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", values["appointment_date"]):
        return {"success": False, "message": "Date must use YYYY-MM-DD format."}
    if not re.fullmatch(r"\d{2}:\d{2}", values["appointment_time"]):
        return {"success": False, "message": "Time must use HH:MM format."}

    try:
        get_supabase_client().table("appointments").insert({**values, "status": "booked"}).execute()
    except Exception as exc:
        logger.exception("Supabase insert error: %s", exc)
        return {"success": False, "message": f"Database error: {exc}"}

    return {"success": True, "message": "Appointment booked successfully."}


def generate_reply(messages: list[ChatMessage]) -> str:
    client = get_gemini_client()
    current_datetime = datetime.now()
    system_instruction = (
        f"{SYSTEM_INSTRUCTION}\n"
        f"Current date, day, and exact local time: "
        f"{current_datetime.strftime('%A, %Y-%m-%d at %I:%M %p')} (24-hour: {current_datetime.strftime('%H:%M')}).\n"
        "Use this exact date and time as the authoritative reference for answering time/date questions "
        "and resolving relative dates such as today, tomorrow, and next week. "
        "If a customer asks for a time today that has already passed, politely let them know the current time and offer a later time today or tomorrow."
    )
    contents = [
        types.Content(
            role="user" if message.role == "user" else "model",
            parts=[types.Part.from_text(text=message.content)],
        )
        for message in messages
    ]

    for _ in range(MAX_TOOL_ROUNDS):
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=TOOLS,
                temperature=0.3,
            ),
        )
        if not response.candidates or not response.candidates[0].content:
            raise HTTPException(status_code=502, detail="Gemini did not return a response.")

        model_content = response.candidates[0].content
        contents.append(model_content)
        function_calls = [
            part.function_call for part in model_content.parts or [] if part.function_call is not None
        ]
        if not function_calls:
            if response.text:
                return response.text
            raise HTTPException(status_code=502, detail="Gemini returned an empty response.")

        function_response_parts = []
        for function_call in function_calls:
            if function_call.name != "book_appointment":
                raise HTTPException(status_code=502, detail="Unsupported operation.")
            result = save_appointment(dict(function_call.args or {}))
            function_response_parts.append(
                types.Part.from_function_response(name=function_call.name, response={"result": result})
            )
        contents.append(types.Content(role="user", parts=function_response_parts))

    raise HTTPException(status_code=502, detail="Could not complete the booking request.")


@app.get("/", include_in_schema=False)
def serve_chat_page() -> FileResponse:
    return FileResponse(Path(__file__).with_name("index.html"))


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    return ChatResponse(reply=generate_reply(request.messages))