"""See barge-in, an ignored "haan" and the end of a turn, offline: no microphone, no API keys.

    python examples/replay.py

The caller is a script played in real time; the recognizer, voice and model are scripted (yapkit.replay).
"""

import asyncio

from yapkit.replay import Replay, Silence, Speech, WaitFor

ANSWER = ("Your order left our store this morning, and the delivery partner will reach you tomorrow between nine "
          "and eleven. You will get the tracking link on WhatsApp before that.")


async def main() -> None:
    replay = Replay(replies=[ANSWER, ANSWER, "Sure, what would you like to change?"], seconds_per_word=0.2)
    result = await replay.run([
        # 1. A turn: the caller speaks, stops, and the agent answers.
        Speech(0.6, heard="where is my order"), Silence(0.3),
        # 2. A listening word while the agent talks: it carries on.
        WaitFor("speaking"), Silence(1.0), Speech(0.6, heard="haan"), Silence(6.0),
        # 3. Real words while the agent talks: it stops, and the caller has the turn.
        Speech(0.6, heard="and the second order?"), Silence(0.3),
        WaitFor("speaking"), Silence(1.0), Speech(1.0, heard="no wait, change the address"), Silence(2.5),
    ])
    for at, name, args in result.events:
        if name in ("on_turn_end", "on_barge_in", "on_backchannel", "on_interrupted"):
            print(f"{at:6.2f}s  {name:<16} {args[0] if args else ''}")
    print()
    for entry in result.transcript:
        cut = "  (cut off)" if entry.get("interrupted") else ""
        print(f"{entry['role']:>9}: {entry['text']}{cut}")


if __name__ == "__main__":
    asyncio.run(main())
