# The Indian-call eval corpus

Cases that say how natural a yapkit call is for Hindi, Hinglish, Marathi and Indian English callers. Run them:

```bash
python -m yapkit.eval run corpus/                     # everything
python -m yapkit.eval run corpus/ --only speech       # what the voice reads (a second, no audio)
python -m yapkit.eval run corpus/ --compare silence   # also with silence-only turn ends, for comparison
python -m yapkit.eval run corpus/ --tag numbers       # one area
python -m yapkit.eval run corpus/ --baseline          # exit 1 if a case in baseline.json now fails
```

The format of a case is documented in `src/yapkit/eval/corpus.py`.

## What is here

- `speech/`: lines a model writes, and what the voice should be given for them. Covers amounts, phone numbers and
  codes, dates and times, written-only Hindi and Marathi, roman Hindi and Marathi, Indian names, markup and openers.
- `calls/`: scripted callers played against a real session. Covers numbers read in groups, lines that stop on "और",
  "मतलब" or "आणि", thinking aloud, a short "हाँ" to a question, hold requests, listening words over the agent, real
  interruptions and noise.
- `recordings/`: recorded phone audio for call cases (see below).
- `baseline.json`: the cases that pass today. `tests/test_eval.py` fails if one of them stops passing.

A case whose `note` starts with "Known gap" describes something yapkit gets wrong today. It stays in the corpus, so
the fix shows up in the numbers.

## Scripted and recorded calls

A scripted call has no real audio: the recognizer returns the `heard` text, and the stand-in turn model says every
pause sounds finished (`turn_prob` 1.0). So a scripted case measures what yapkit's word rules decide, under the worst
audio model.

A recorded call replays real caller audio through Silero VAD and Smart Turn. To add one:

1. Record the caller's side of a phone call: mono WAV, 8 kHz (phone line) or 16 kHz. Get the caller's consent,
   and keep real names, numbers and addresses out of the corpus unless the speaker agreed to publish them.
2. Cut it into the caller's lines and put them under `recordings/<case-id>/`.
3. Write a call case with `["audio", "../recordings/<case-id>/1.wav", "what the recognizer would hear"]` steps (paths
   are relative to the case file) and the expected turns.

Recorded cases run one at a time, so their timing isn't skewed by other cases.
