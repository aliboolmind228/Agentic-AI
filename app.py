import os
import re
import streamlit as st
import time
from dotenv import load_dotenv

# LLMs and tools
from groq import Groq
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage, AnyMessage
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator


_ = load_dotenv()


# ---------- Config ----------
DEFAULT_GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")


# ---------- Simple Groq chat helper ----------
def groq_chat(messages: list[dict], model: str = DEFAULT_GROQ_MODEL, max_tokens: int | None = None, temperature: float = 0.0) -> str:
    client = Groq()
    backoffs = [2, 5, 10, 15]
    for i, delay in enumerate([0] + backoffs):
        if delay:
            time.sleep(delay)
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            # Retry on rate limit; bubble up others
            if "RateLimitError" in type(e).__name__ or "rate_limit" in str(e).lower():
                if i == len(backoffs):
                    raise
                continue
            raise


# ---------- ReAct Agent (simple, local tools) ----------
def calculate(expr: str) -> str:
    try:
        return str(eval(expr))
    except Exception as exc:
        return f"calc error: {exc}"


def average_dog_weight(name: str) -> str:
    if name in "Scottish Terrier":
        return "Scottish Terriers average 20 lbs"
    if name in "Border Collie":
        return "a Border Collies average weight is 37 lbs"
    if name in "Toy Poodle":
        return "a toy poodles average weight is 7 lbs"
    return "An average dog weights 50 lbs"


KNOWN_ACTIONS = {
    "calculate": calculate,
    "average_dog_weight": average_dog_weight,
}

ACTION_RE = re.compile(r"^Action: (\w+): (.*)$")


def run_react_agent(user_question: str, system_prompt: str, max_tokens: int | None = None, temperature: float = 0.0) -> list[str]:
    messages: list[dict] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    turns: list[str] = []

    next_prompt = user_question
    for _ in range(6):
        messages.append({"role": "user", "content": next_prompt})
        reply = groq_chat(messages, max_tokens=max_tokens, temperature=temperature)
        turns.append(reply)
        actions = [ACTION_RE.match(a) for a in reply.split("\n") if ACTION_RE.match(a)]
        if not actions:
            break
        action, action_input = actions[0].groups()
        if action not in KNOWN_ACTIONS:
            next_prompt = "Observation: bad tool name, retry"
            continue
        observation = KNOWN_ACTIONS[action](action_input)
        next_prompt = f"Observation: {observation}"
        messages.append({"role": "assistant", "content": reply})
    return turns


# ---------- LangGraph Agent with Tavily tool ----------
class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


class SearchAgent:
    def __init__(self, model: ChatGroq, tools: list, system: str = ""):
        self.system = system
        graph = StateGraph(AgentState)
        graph.add_node("llm", self.call_llm)
        graph.add_node("action", self.take_action)
        graph.add_conditional_edges("llm", self.exists_action, {True: "action", False: END})
        graph.add_edge("action", "llm")
        graph.set_entry_point("llm")
        self.graph = graph.compile()
        self.tools = {t.name: t for t in tools}
        self.model = model.bind_tools(tools)

    def call_llm(self, state: AgentState):
        msgs = state["messages"]
        if self.system:
            msgs = [SystemMessage(content=self.system)] + msgs
        # Retry on rate limits
        backoffs = [0, 2, 5, 10, 15]
        last_err = None
        for delay in backoffs:
            if delay:
                time.sleep(delay)
            try:
                message = self.model.invoke(msgs)
                break
            except Exception as e:
                if "RateLimitError" in type(e).__name__ or "rate_limit" in str(e).lower():
                    last_err = e
                    continue
                raise
        else:
            raise last_err if last_err else RuntimeError("Rate limit retry failed")
        return {"messages": [message]}

    def exists_action(self, state: AgentState):
        result = state["messages"][-1]
        return len(result.tool_calls) > 0

    def take_action(self, state: AgentState):
        tool_calls = state["messages"][-1].tool_calls
        results = []
        for t in tool_calls:
            result = self.tools[t["name"]].invoke(t["args"])
            results.append(ToolMessage(tool_call_id=t["id"], name=t["name"], content=str(result)))
        return {"messages": results}


def build_search_agent(system_prompt: str, max_tokens: int | None = None, temperature: float = 0.0) -> SearchAgent:
    chat = ChatGroq(model=DEFAULT_GROQ_MODEL, max_tokens=max_tokens, temperature=temperature)
    tavily_tool = TavilySearch(max_results=3)
    return SearchAgent(chat, [tavily_tool], system=system_prompt)


# ---------- Essay Writer ----------
def write_essay(topic: str, words: int, style: str) -> str:
    system = "You are a helpful writing assistant. Write clear, well-structured prose."
    user = f"Write a {words}-word essay on: {topic}. Style: {style}. Include an intro and conclusion."
    return groq_chat([
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ])


# ---------- UI ----------
st.set_page_config(page_title="Research Agents", layout="wide")

st.title("Boolmind Search Agents")
with st.sidebar:
    st.header("Configuration")
    st.write("Keys are read from .env: GROQ_API_KEY, TAVILY_API_KEY")
    model_name = st.text_input("Groq model", value=DEFAULT_GROQ_MODEL)
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)
    max_tokens = st.number_input("Max output tokens (optional)", min_value=0, max_value=8192, value=0, step=64, help="Set >0 to limit output length and reduce TPM usage")
    if model_name and model_name != DEFAULT_GROQ_MODEL:
        DEFAULT_GROQ_MODEL = model_name
    if max_tokens <= 0:
        max_tokens = None

tabs = st.tabs(["ReAct", "Web Search", "Essay Writer"]) 

with tabs[0]:
    st.subheader("ReAct Agent")
    default_system = (
        "You run in a loop of Thought, Action, PAUSE, Observation.\n"
        "Use Action to run one of: calculate | average_dog_weight"
    )
    system = st.text_area("System Prompt", value=default_system)
    q = st.text_input("Question", value="I have 2 dogs, a border collie and a scottish terrier. What is their combined weight?")
    if st.button("Run ReAct", type="primary"):
        turns = run_react_agent(q, system, max_tokens=max_tokens, temperature=temperature)
        for i, t in enumerate(turns, 1):
            st.markdown(f"**Turn {i}:**\n\n{t}")

with tabs[1]:
    st.subheader("Web Search Agent")
    prompt = st.text_area(
        "System Prompt",
        value=(
            "You are a smart research assistant. Use the search tool to look up information. "
            "Make multiple calls if helpful."
        ),
    )
    user_msg = st.text_input("User message", value="What is the weather in SF and LA today?")
    if st.button("Run Search Agent"):
        agent = build_search_agent(prompt, max_tokens=max_tokens, temperature=temperature)
        messages = [HumanMessage(content=user_msg)]
        # simple retry on rate limit
        backoffs = [0, 2, 5, 10, 15]
        last_err = None
        for delay in backoffs:
            if delay:
                time.sleep(delay)
            try:
                result = agent.graph.invoke({"messages": messages})
                break
            except Exception as e:
                if "RateLimitError" in type(e).__name__ or "rate_limit" in str(e).lower():
                    last_err = e
                    continue
                raise
        else:
            raise last_err if last_err else RuntimeError("Rate limit retry failed")
        st.write(result["messages"][-1].content)

with tabs[2]:
    st.subheader("Essay Writer")
    topic = st.text_input("Topic", value="Impact of AI in education")
    words = st.slider("Word count", min_value=200, max_value=1500, value=500, step=50)
    style = st.selectbox("Style", ["informative", "persuasive", "analytical", "creative"], index=0)
    if st.button("Generate Essay"):
        essay = write_essay(topic, words, style)
        st.write(essay)


