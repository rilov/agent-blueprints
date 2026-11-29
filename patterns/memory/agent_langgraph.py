"""Memory with LangGraph: the same chain as a graph, and a vector store for memory.

    recall  ->  gather  ->  decide  ->  draft  ->  check  ->  remember

The steps and prompts are the same as agent.py. Two things change:

1. The chain is a LangGraph graph. Each step is a node.
2. Memory lives in LangGraph's store instead of a JSON file. The store has a
   vector index, so recall searches by meaning. "Can I bike to the market?"
   finds "The bike's tire is fixed." even though the words don't match.

Who sees what is done with namespaces, like folders:

    ("people", "me", "facts")          only me
    ("households", "home", "facts")    me and Sam
    ("households", "home", "lessons")  lessons from past mistakes

Recall only searches the namespaces of the person asking. Ben's searches
never look in our household's namespaces.

The store here is InMemoryStore, so memory is gone when the program ends.
Swap it for LangGraph's PostgresStore to keep it between runs.

Run it (needs a chat model, an embedding model and your API key):
    MODEL=openai:gpt-4.1 python agent_langgraph.py
    EMBEDDINGS defaults to openai:text-embedding-3-small (1536 dimensions).
"""
import json  # Reads the facts the model sends back.
import os    # Reads MODEL, EMBEDDINGS and EMBEDDING_DIMS.
import re    # Finds times like 09:10 in the reply.
import sys   # Stops with a clear message if MODEL is missing.
from dataclasses import dataclass
from typing import TypedDict

from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore

# Same facts, times and prompts as agent.py, so the two versions can be compared.
from agent import (BIKE_LAST_CHECKED, BUS_OUT, DECIDE_PROMPT, DRAFT_PROMPT, EXTRACT_PROMPT,
                   LEAVE_HOME, QUESTION, CallCounter, check_bike, check_bus,
                   check_calendar, check_weather)

HOUSEHOLD = {"me": "home", "sam": "home", "ben": "ben-house"}


def fact_namespaces(person: str) -> list:
    """The namespaces this person's recall may search: their own, and their household's."""
    return [("people", person, "facts"), ("households", HOUSEHOLD[person], "facts")]


def lesson_namespace(person: str) -> tuple:
    """Lessons are shared with the household, so Sam learns from my mistakes too."""
    return ("households", HOUSEHOLD[person], "lessons")


@dataclass
class Context:
    """Who is asking, and when. LangGraph passes this to every node as runtime.context."""
    person: str
    today: str


class State(TypedDict, total=False):
    """What the nodes hand to each other. Each node adds its part."""
    question: str
    memory: list
    lessons: list
    facts: dict
    decision: dict
    reply: str


def build_graph(model, store):
    """Build the six-node graph and return it, compiled with the store.

    Called by: main(), once. The same graph is used for every question.
    """
    decide_chain = DECIDE_PROMPT | model | StrOutputParser()
    draft_chain = DRAFT_PROMPT | model | StrOutputParser()

    def recall(state: State, runtime: Runtime[Context]) -> dict:
        """Search memory by meaning, only in namespaces this person may see."""
        person = runtime.context.person
        found = []
        for namespace in fact_namespaces(person):
            found += runtime.store.search(namespace, query=state["question"], limit=5)
        lessons = runtime.store.search(lesson_namespace(person), limit=10)
        memory = [{"text": item.value["text"], "date": item.value["date"]} for item in found]
        print(f"  0. recall   -> {len(memory)} fact(s), {len(lessons)} lesson(s)")
        for item in found:
            print(f"                 {item.value['text']} (match {item.score:.2f})")
        return {"memory": memory, "lessons": [item.value["text"] for item in lessons]}

    def gather(state: State) -> dict:
        """Collect the same four facts as Part 5."""
        print("  1. gather   -> 4 facts")
        return {"facts": {"weather": check_weather(), "calendar": check_calendar(),
                          f"bike (checked {BIKE_LAST_CHECKED})": check_bike(),
                          "bus": check_bus()}}

    def decide(state: State) -> dict:
        """The model picks bike or bus, using the facts and what it recalled."""
        facts = "\n".join(f"- {name}: {text}" for name, text in state["facts"].items())
        memory = "\n".join(f"- {m['text']} (told on {m['date']})" for m in state["memory"]) or "- nothing yet"
        line = decide_chain.invoke({"facts": facts, "memory": memory}).strip()
        way, _, reason = line.partition(":")
        way = way.strip().strip(".'\"`*").lower()
        if way not in ("bike", "bus"):
            raise ValueError(f"The decide step answered '{line}', not bike or bus.")
        print(f"  2. decide   -> {way}: {reason.strip()}")
        return {"decision": {"way": way, "reason": reason.strip(),
                             "bus_time": BUS_OUT[0] if way == "bus" else None}}

    def draft(state: State) -> dict:
        """The model writes the reply, with past lessons in its instructions."""
        d = state["decision"]
        allowed = (f"Leave home at {LEAVE_HOME}. Take Bus 12 at {d['bus_time']}."
                   if d["way"] == "bus" else f"Leave home at {LEAVE_HOME} by bike.")
        lessons = "\n".join(f"- {lesson}" for lesson in state["lessons"]) or "- none yet"
        reply = draft_chain.invoke({"allowed": allowed, "way": d["way"],
                                    "reason": d["reason"], "lessons": lessons})
        print(f"  3. draft    -> {reply}")
        return {"reply": reply}

    def check(state: State) -> dict:
        """A gate: only send the reply if every time is on the timetable."""
        wrong = [t for t in re.findall(r"\d{2}:\d{2}", state["reply"])
                 if t not in set(BUS_OUT + [LEAVE_HOME])]
        if wrong:
            print(f"  4. check    -> STOP: times not on the timetable: {', '.join(wrong)}")
            return {"reply": None}
        print("  4. check    -> OK: every time is on the timetable.")
        return {}

    def remember(state: State, runtime: Runtime[Context]) -> dict:
        """Log the run in the household's namespace. index=False: runs aren't searched by meaning."""
        person, today = runtime.context.person, runtime.context.today
        key = f"{today}-{person}"
        runtime.store.put(("households", HOUSEHOLD[person], "runs"), key,
                          {"goal": state["question"], "decision": state["decision"]["way"],
                           "reply": state["reply"], "date": today}, index=False)
        print(f"  5. remember -> saved run {key}")
        return {}

    graph = StateGraph(State, context_schema=Context)
    steps = [("recall", recall), ("gather", gather), ("decide", decide),
             ("draft", draft), ("check", check), ("remember", remember)]
    for name, step in steps:
        graph.add_node(name, step)
    graph.add_edge(START, "recall")
    for (a, _), (b, _) in zip(steps, steps[1:]):
        graph.add_edge(a, b)
    graph.add_edge("remember", END)
    return graph.compile(store=store)


def ask(graph, person: str, today: str) -> None:
    """Run the graph for one question and print the answer and the model call count."""
    counter = CallCounter()
    print(f"{person.capitalize()} ({today}): {QUESTION}")
    try:
        result = graph.invoke({"question": QUESTION}, context=Context(person, today),
                              config={"callbacks": [counter]})
    except ValueError as exc:
        print(f"  {exc} Stopping.\nModel calls: {counter.count}\n")
        return
    print(f"Answer: {result.get('reply') or 'Nothing sent. The check stopped the chain.'}")
    print(f"Model calls: {counter.count} (1 to decide, 1 to draft)\n")


def remember_facts(model, store, person: str, message: str, today: str) -> None:
    """Ask the model for lasting facts in a message, and put them in the store.

    The key is the topic, so a new "bike" fact replaces the old one in the
    same namespace. That's how "flat" becomes "fixed".
    """
    counter = CallCounter()
    print(f"{person.capitalize()} ({today}): \"{message}\"")
    raw = (EXTRACT_PROMPT | model | StrOutputParser()).invoke(
        {"message": message}, config={"callbacks": [counter]})
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        facts = json.loads(raw)
    except json.JSONDecodeError:
        print(f"  The model's answer was not a JSON list, so nothing was saved: {raw}\n")
        return
    for fact in facts:
        namespace = (("households", HOUSEHOLD[person], "facts") if fact.get("shared")
                     else ("people", person, "facts"))
        replacing = store.get(namespace, fact["topic"])
        store.put(namespace, fact["topic"], {"text": fact["text"], "date": today, "source": person})
        note = f", replaces '{replacing.value['text']}'" if replacing else ""
        print(f"  saved fact: {fact['text']} ({namespace[0]}/{namespace[1]}{note})")
    if not facts:
        print("  nothing worth remembering")
    print(f"Model calls: {counter.count}\n")


def save_lesson(store, person: str, lesson: str) -> None:
    """Save a lesson from the assistant's own mistake. Outside-world problems get no lesson."""
    store.put(lesson_namespace(person), f"lesson-{len(store.search(lesson_namespace(person)))+1}",
              {"text": lesson})
    print(f"Lesson saved: {lesson}\n")


def make_store(embeddings, dims: int) -> InMemoryStore:
    """A store with a vector index on the "text" field of each memory."""
    return InMemoryStore(index={"embed": embeddings, "dims": dims, "fields": ["text"]})


def play_week(model, store) -> None:
    """The same week as example.py and agent.py."""
    graph = build_graph(model, store)

    print("=== Saturday: no memory yet ===")
    ask(graph, "me", "2026-11-21")
    save_lesson(store, "me", "Start with the decision and the reason. If it's the bus, name Bus 12.")
    remember_facts(model, store, "me", "Yes, the tire's flat. I'll fix it this week.", "2026-11-21")

    print("=== Wednesday: I tell it two things ===")
    remember_facts(model, store, "me", "Bike's fixed, by the way.", "2026-11-25")
    remember_facts(model, store, "me", "If it's raining, I'd rather take the bus.", "2026-11-25")

    print("=== Friday: same question, with memory ===")
    ask(graph, "me", "2026-11-27")

    print("=== Friday: Sam asks the same question ===")
    ask(graph, "sam", "2026-11-27")

    print("=== Searching by meaning ===")
    query = "is my bicycle working?"
    for namespace in fact_namespaces("me"):
        for item in store.search(namespace, query=query, limit=1):
            print(f"\"{query}\" in {namespace[0]}/{namespace[1]} -> {item.value['text']} (match {item.score:.2f})")
    print(f"Ben finds {sum(len(store.search(ns, query=query)) for ns in fact_namespaces('ben'))} "
          "facts from our house.")


def main():
    """Start here.  MODEL=openai:gpt-4.1 python agent_langgraph.py"""
    if not os.environ.get("MODEL"):
        sys.exit("This needs an AI model. Set MODEL and your API key first.")
    from langchain.chat_models import init_chat_model
    from langchain.embeddings import init_embeddings

    model = init_chat_model(os.environ["MODEL"])
    embeddings = init_embeddings(os.environ.get("EMBEDDINGS", "openai:text-embedding-3-small"))
    store = make_store(embeddings, int(os.environ.get("EMBEDDING_DIMS", "1536")))
    play_week(model, store)


if __name__ == "__main__":
    main()
