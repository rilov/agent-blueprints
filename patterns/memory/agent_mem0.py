"""Memory with Mem0: a memory library does the saving and the searching.

    recall  ->  gather  ->  decide  ->  draft  ->  check  ->  remember

The steps and prompts are the same as agent.py. What changes is memory:

- Saving: you hand Mem0 what the person said. Mem0 asks the model which
  facts are worth keeping, turns them into vectors, and stores them.
  You don't write an extraction prompt.
- Searching: Mem0 searches by meaning, filtered by owner.
- Owners: Mem0 keeps memories per user_id. The household gets its own id,
  "household-home", so me and Sam can share the bike facts.

One thing to know: this version of Mem0 only ever adds memories. It doesn't
update or delete them. So after Wednesday, both "the tire is flat" (21 Nov)
and "the tire is fixed" (25 Nov) are stored. Each memory keeps its date, and
the decide step trusts the newer one. Same rule as the article: newer wins.

Everything is stored in a local folder, mem0-data/, next to this file.
Mem0's anonymous usage telemetry is switched off below.

Run it (needs a chat model, an embedding model and your API key):
    MODEL=openai:gpt-4.1 python agent_mem0.py
    EMBEDDINGS defaults to openai:text-embedding-3-small (1536 dimensions).
"""
import logging # Hides Mem0's notes about optional extras (spaCy, fastembed) we don't need.
import os      # Reads MODEL, EMBEDDINGS and EMBEDDING_DIMS.
import re      # Finds times like 09:10 in the reply.
import shutil  # Clears mem0-data/ so each run starts from an empty memory.
import sys     # Stops with a clear message if MODEL is missing.
from pathlib import Path

os.environ.setdefault("MEM0_TELEMETRY", "False")  # Must be set before mem0 is imported.

from langchain_core.output_parsers import StrOutputParser
from mem0 import Memory

logging.getLogger("mem0").setLevel(logging.ERROR)

# Same facts, times and prompts as agent.py, so the versions can be compared.
from agent import (BIKE_LAST_CHECKED, BUS_OUT, DECIDE_PROMPT, DRAFT_PROMPT, LEAVE_HOME,
                   QUESTION, CallCounter, check_bike, check_bus, check_calendar,
                   check_weather)

DATA = Path(__file__).with_name("mem0-data")
HOUSEHOLD = {"me": "household-home", "sam": "household-home", "ben": "household-ben"}


def make_memory(model, embeddings, dims: int) -> Memory:
    """Create a Mem0 memory that uses our LangChain model and stores data locally.

    Called by: main(). Starts empty each run, so the week plays the same way.
    """
    shutil.rmtree(DATA, ignore_errors=True)
    return Memory.from_config({
        "llm": {"provider": "langchain", "config": {"model": model}},
        "embedder": {"provider": "langchain", "config": {"model": embeddings}},
        "vector_store": {"provider": "qdrant",
                         "config": {"collection_name": "market", "path": str(DATA / "qdrant"),
                                    "embedding_model_dims": dims, "on_disk": True}},
        "history_db_path": str(DATA / "history.db"),
    })


def owners(person: str) -> list:
    """Whose memories this person may read: their own, and their household's."""
    return [person, HOUSEHOLD[person]]


# ---- The chain ----

def recall(memory: Memory, person: str, question: str) -> tuple:
    """Search facts by meaning in each owner this person may read, and load lessons."""
    facts = []
    for owner in owners(person):
        found = memory.search(question, filters={"user_id": owner, "kind": "fact"}, top_k=5)
        facts += found["results"]
    lessons = memory.get_all(filters={"user_id": HOUSEHOLD[person], "kind": "lesson"})["results"]
    print(f"  0. recall   -> {len(facts)} fact(s), {len(lessons)} lesson(s)")
    for fact in facts:
        print(f"                 {fact['memory']} ({fact['metadata']['date']}, match {fact['score']:.2f})")
    return facts, [lesson["memory"] for lesson in lessons]


def gather() -> dict:
    """Collect the same four facts as Part 5."""
    print("  1. gather   -> 4 facts")
    return {"weather": check_weather(), "calendar": check_calendar(),
            f"bike (checked {BIKE_LAST_CHECKED})": check_bike(), "bus": check_bus()}


def decide(model, facts: dict, recalled: list, config) -> dict:
    """The model picks bike or bus. Every memory shows its date, so newer can win."""
    lines = "\n".join(f"- {name}: {text}" for name, text in facts.items())
    memory = "\n".join(f"- {m['memory']} (told on {m['metadata']['date']})" for m in recalled) or "- nothing yet"
    line = (DECIDE_PROMPT | model | StrOutputParser()).invoke(
        {"facts": lines, "memory": memory}, config=config).strip()
    way, _, reason = line.partition(":")
    way = way.strip().strip(".'\"`*").lower()
    if way not in ("bike", "bus"):
        raise ValueError(f"The decide step answered '{line}', not bike or bus.")
    print(f"  2. decide   -> {way}: {reason.strip()}")
    return {"way": way, "reason": reason.strip(), "bus_time": BUS_OUT[0] if way == "bus" else None}


def draft(model, decision: dict, lessons: list, config) -> str:
    """The model writes the reply, with past lessons in its instructions."""
    allowed = (f"Leave home at {LEAVE_HOME}. Take Bus 12 at {decision['bus_time']}."
               if decision["way"] == "bus" else f"Leave home at {LEAVE_HOME} by bike.")
    reply = (DRAFT_PROMPT | model | StrOutputParser()).invoke(
        {"allowed": allowed, "way": decision["way"], "reason": decision["reason"],
         "lessons": "\n".join(f"- {lesson}" for lesson in lessons) or "- none yet"}, config=config)
    print(f"  3. draft    -> {reply}")
    return reply


def check(reply: str):
    """A gate: only send the reply if every time is on the timetable."""
    wrong = [t for t in re.findall(r"\d{2}:\d{2}", reply) if t not in set(BUS_OUT + [LEAVE_HOME])]
    if wrong:
        print(f"  4. check    -> STOP: times not on the timetable: {', '.join(wrong)}")
        return None
    print("  4. check    -> OK: every time is on the timetable.")
    return reply


def remember(memory: Memory, person: str, decision: dict, reply, today: str) -> None:
    """Log the run, word for word. infer=False: Mem0 stores it as is, with no model call."""
    memory.add(f"Run on {today}: chose {decision['way']}. Reply: {reply}",
               user_id=HOUSEHOLD[person], infer=False, metadata={"kind": "run", "date": today})
    print("  5. remember -> saved this run")


def ask(model, memory: Memory, person: str, today: str) -> None:
    """Run the six steps for one question."""
    counter = CallCounter()
    config = {"callbacks": [counter]}
    print(f"{person.capitalize()} ({today}): {QUESTION}")
    recalled, lessons = recall(memory, person, QUESTION)
    facts = gather()
    try:
        decision = decide(model, facts, recalled, config)
    except ValueError as exc:
        print(f"  {exc} Stopping.\nModel calls: {counter.count}\n")
        return
    reply = check(draft(model, decision, lessons, config))
    remember(memory, person, decision, reply, today)
    print(f"Answer: {reply or 'Nothing sent. The check stopped the chain.'}")
    print(f"Model calls: {counter.count} (1 to decide, 1 to draft)\n")


# ---- Telling it things ----

def tell(memory: Memory, person: str, message: str, today: str, shared: bool) -> None:
    """Give Mem0 something the person said. Mem0 decides which facts to keep.

    shared=True files it under the household, so Sam sees it too. Mem0 doesn't
    know who shares what; we say so when we save.
    """
    owner = HOUSEHOLD[person] if shared else person
    print(f"{person.capitalize()} ({today}): \"{message}\"")
    result = memory.add([{"role": "user", "content": message}], user_id=owner,
                        metadata={"kind": "fact", "date": today, "created_at": f"{today}T12:00:00+00:00"})
    for item in result["results"]:
        print(f"  {item['event']}: {item['memory']} ({owner})")
    if not result["results"]:
        print("  Mem0 kept nothing from this")
    print()


def save_lesson(memory: Memory, person: str, lesson: str, today: str) -> None:
    """Save a lesson word for word (infer=False), shared with the household."""
    memory.add(lesson, user_id=HOUSEHOLD[person], infer=False,
               metadata={"kind": "lesson", "date": today})
    print(f"Lesson saved: {lesson}\n")


def play_week(model, memory: Memory) -> None:
    """The same week as example.py and agent.py."""
    print("=== Saturday: no memory yet ===")
    ask(model, memory, "me", "2026-11-21")
    save_lesson(memory, "me", "Start with the decision and the reason. If it's the bus, name Bus 12.",
                "2026-11-21")
    tell(memory, "me", "Yes, the tire's flat. I'll fix it this week.", "2026-11-21", shared=True)

    print("=== Wednesday: I tell it two things ===")
    tell(memory, "me", "Bike's fixed, by the way.", "2026-11-25", shared=True)
    tell(memory, "me", "If it's raining, I'd rather take the bus.", "2026-11-25", shared=False)

    print("=== Friday: same question, with memory ===")
    ask(model, memory, "me", "2026-11-27")

    print("=== Friday: Sam asks the same question ===")
    ask(model, memory, "sam", "2026-11-27")

    print("=== Ben, our neighbour ===")
    found = sum(len(memory.search(QUESTION, filters={"user_id": o})["results"]) for o in owners("ben"))
    print(f"Ben finds {found} memories from our house.")
    print(f"Everything Mem0 stored is in {DATA.name}/.")


def main():
    """Start here.  MODEL=openai:gpt-4.1 python agent_mem0.py"""
    if not os.environ.get("MODEL"):
        sys.exit("This needs an AI model. Set MODEL and your API key first.")
    from langchain.chat_models import init_chat_model
    from langchain.embeddings import init_embeddings

    model = init_chat_model(os.environ["MODEL"])
    embeddings = init_embeddings(os.environ.get("EMBEDDINGS", "openai:text-embedding-3-small"))
    play_week(model, make_memory(model, embeddings, int(os.environ.get("EMBEDDING_DIMS", "1536"))))


if __name__ == "__main__":
    main()
