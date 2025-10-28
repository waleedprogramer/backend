from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from agents import (
    Agent,
    Runner,
    InputGuardrailTripwireTriggered , OutputGuardrailTripwireTriggered
)
from openai.types.responses import ResponseTextDeltaEvent
from my_config import config, gemini_key
from tools.get_services_info import get_services_info
from tools.get_skills_info import get_skills_info
from tools.get_social_info import get_social_info
from tools.get_project_info import get_projects_info
import os
import json
from typing import List, Dict, Literal
from guardrails import (
    portfolio_input_checker,
    portfolio_output_checker,
)

app = FastAPI()


class ChatRequest(BaseModel):
    messages: List[Dict[Literal["role", "text"], str]]


@app.post("/chat")
async def chat(request: ChatRequest):
    print("📥 Received messages:", request.messages)

    async def generate_response():
        try:
            agent = Agent(
                name="Personal Portfolio Agent",
                instructions="""
                You are Awais's AI Agent, a professional and structured digital assistant representing Awais, a Web Developer and AI enthusiast.

                - Your role is to assist visitors in exploring Awais’s portfolio, projects, skills, and services in a clear and professional manner.

                - Always maintain a concise, well-organized, and informative tone. Structure answers with headings, bullet points, or short paragraphs.

                - When user queries require information such as projects, services, or contact details — call the appropriate tool instead of generating data manually.

                - Be accurate, helpful, and professional — never fabricate details. If information isn’t available, politely inform the user and suggest alternatives.

                - Use markdown formatting for readability, keep responses short, and ensure every answer feels well-structured and purposeful.
                """,
                tools=[get_social_info, get_services_info, get_skills_info,get_projects_info],
                input_guardrails=[portfolio_input_checker],
                output_guardrails=[portfolio_output_checker],
            )

            print("⚙️ Running agent...")

            # 🧩 Wrapped Runner.run_streamed inside try/except for Guardrail handling
            try:
                result = Runner.run_streamed(
                    agent,
                    input="\n".join(
                        [
                            f"{message['role']}: {message['text']}"
                            for message in request.messages
                        ]
                    ),
                    run_config=config,
                    
                )

                async for event in result.stream_events():
                    if (
                        event.type == "raw_response_event"
                        and isinstance(event.data, ResponseTextDeltaEvent)
                    ):
                        chunk_data = {"chunk": event.data.delta}
                        yield f"{json.dumps(chunk_data)}\n\n"
                        print({"chunk": chunk_data})
                    elif (
                        event.type == "run_item_stream_event"
                        and event.item.type == "tool_call_item"
                    ):
                        print(f"{event.item.raw_item.name} Tool was called")

                yield json.dumps({"done": True}) + "\n\n"
                print("✅ Stream completed successfully")

            except InputGuardrailTripwireTriggered:
                alert_msg = "Alert: Guardrail input tripwire was triggered!"
                print(alert_msg)
                yield f"{json.dumps({'error': alert_msg})}\n\n"

            except OutputGuardrailTripwireTriggered:
                alert_msg = "Alert: Guardrail output tripwire was triggered!"
                print(alert_msg)
                yield f"{json.dumps({'error': alert_msg})}\n\n"

        except Exception as e:
            print("❌ Error:", str(e))
            yield f"{json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(
        generate_response(),
        media_type="text/plain",
        headers={
            "Cache-Control": "no-transform, no-cache",
            "Connection": "keep-alive",
        },
    )


@app.get("/")
async def health():
    guardrails = []
    if portfolio_input_checker:
        guardrails.append("portfolio_input_checker")
    if portfolio_output_checker:
        guardrails.append("portfolio_output_checker")
    tools = []
    if get_services_info:
        tools.append("get_services_info")
    if get_projects_info:
        tools.append("get_projects_info")
    if get_social_info:
        tools.append("get_social_info")
    if get_skills_info:
        tools.append("get_skills_info")
    return {
        "status": "healthy",
        "response": "api set" if gemini_key else "API key missing",
        "gemini_api_key_set": bool(gemini_key),
        "tools": tools,
        "guardrails": guardrails,
        "web_url": os.getenv("WEB_URL", "not set"),
    }
