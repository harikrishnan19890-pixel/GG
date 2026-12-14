# live_config.py
# Settings shared by both voice agents

import os
import asyncio

from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import search_notes

# Load environment variables from .env
load_dotenv()

# Initialize Gemini Developer API client
gemini = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(
        api_version="v1beta"
    )
)

# Supported Gemini Live model for Gemini Developer API (API-key authentication)
# (gemini-live-2.5-flash-native-audio is the Vertex AI model ID; v1beta API-key
# auth uses gemini-2.5-flash-native-audio-preview-12-2025 or gemini-4-live)
MODEL = "gemini-2.5-flash-native-audio-preview-12-2025"

# Declare the search_notes tool
search_notes_tool = {
    "name": "search_notes",
    "description": "Search the student's PDF notes for a topic.",
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "query": {
                "type": "STRING",
                "description": "The topic to search for in the student's notes."
            }
        },
        "required": ["query"]
    }
}

# Gemini Live session configuration
CONFIG = {
    "response_modalities": ["AUDIO"],

    "system_instruction": (
        "You are Study Buddy, a friendly voice tutor. "
        "Keep answers short, like a real conversation. "
        "Use search_notes for anything about the student's notes "
        "and say which file you used."
    ),

    "tools": [
        {
            "function_declarations": [search_notes_tool]
        }
    ],

    "input_audio_transcription": {},
    "output_audio_transcription": {},
}


# Handle Gemini tool calls
async def answer_tool_call(session, tool_call):

    replies = []

    for fc in tool_call.function_calls:

        print(f"  🛠  {fc.name}({fc.args})")

        if fc.name == "search_notes":

            result = await asyncio.to_thread(
                search_notes,
                **(fc.args or {})
            )

        else:
            result = "Unknown tool"

        replies.append(
            types.FunctionResponse(
                id=fc.id,
                name=fc.name,
                response={"result": result}
            )
        )

    await session.send_tool_response(
        function_responses=replies
    )