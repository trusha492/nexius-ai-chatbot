import streamlit as st

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage
)

from src.limits import reserve_model_call

def get_llm():

    api_key = st.secrets.get("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError("Gemini API key is not configured.")

    return ChatGoogleGenerativeAI(
        model=st.secrets.get(
            "GEMINI_MODEL",
            "gemini-2.5-flash"
        ),
        google_api_key=api_key,
        max_tokens=1024,
        timeout=60,
        max_retries=0
    )

def extract_text(message):

    content = message.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):

        return "".join(
            item if isinstance(item, str)
            else item.get("text", "")
            if isinstance(item, dict)
            and item.get("type") == "text"
            and not item.get("thought")
            else ""
            for item in content
        )

    return ""

def build_history(history):

    messages = []

    # Use the latest four completed turns.
    for item in history[-8:]:

        content = item["content"][:3000]

        if item["role"] == "user":
            messages.append(
                HumanMessage(content=content)
            )
        else:
            messages.append(
                AIMessage(content=content)
            )

    return messages

def invoke_model(model, messages):

    reserve_model_call()

    return model.invoke(messages)

def stream_answer(llm, system_prompt, history, question):

    reserve_model_call()

    messages = [
        SystemMessage(content=system_prompt),
        *build_history(history),
        HumanMessage(content=question)
    ]

    for chunk in llm.stream(messages):

        text = extract_text(chunk)

        if text:
            yield text