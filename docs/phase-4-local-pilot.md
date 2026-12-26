# Phase 4: Local Model Pilot Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

Status: **FAIL. The model named the right hypothesis in 20.1% of the questions, and chance is 20%.** See the [result](#result-fail). The pilot was first skipped after the trial and ran later, with unchanged settings.

**Goal:** Find out, for free, whether a small model on this computer names the correct hypothesis more often than chance.

**Architecture:** The installed `llama-server` runs one model file on this computer. A small client talks to it and takes the place of the paid one. The snapshots, the record of answers, the pass rule and the report stay as they are in `pilot.py` and `llm.py`.

**Tech Stack:** Python standard library for the requests, `llama-server` 0.6.0 (build 11429, already installed). No new Python package.

**Spec:** [phase-4-plan.md](phase-4-plan.md), stage C. This plan replaces its paid pilot and changes only what is listed here.

## What stays and what changes

| | Paid pilot (cancelled) | Local pilot |
|---|---|---|
| Questions | 320 snapshots, 32 asked twice, development laws, seeds 6300–6307 | Same. These seeds were never run |
| System prompt and field explanations | Fixed | Same, word for word |
| Pass rule | 95% interval of accuracy − 20% above 0, laws and seeds resampled | Same |
| Bad answer | One retry, then zeros and a count | Same |
| Model | `claude-opus-5-6` | Qwen3.5-4B |
| Answer format | Sent to the API as a schema | Schema, **and** described in the question, because the local server does not show the schema to the model |
| Cost | Dollars, with a cap | Free. The command has no paid path |

The added text, at the end of every question:

```text
Answer with one JSON object and nothing else. It has exactly these five keys:
exponential, power, logarithmic, polynomial, logistic. Each value is an object
with "reason" (one short sentence) and then "advice" (a number from -1 to 1).
```

## Decisions to approve

1. **Model: Qwen3.5-4B, 4-bit** (`Q4_K_M`). It is free under Apache 2.0, and the file comes from the makers of `llama.cpp`. The computer has 15 GB of memory, but only about 5 GB was free when checked. A 9B model would not fit safely.
2. **One download of 3.03 GB**, stored outside the repository's history:

   | | |
   |---|---|
   | Source | `huggingface.co/ggml-org/Qwen3.5-4B-GGUF`, revision `8d43d974efc48399cb58957ad49c8b26bf5a109c` |
   | File | `Qwen3.5-4B-Q4_K_M.gguf`, 3,032,091,584 bytes |
   | SHA-256 | `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14` |

3. **Processor only.** The NVIDIA driver does not respond. Repairing it is a change to your system and not part of this plan.
4. **At most 12 hours** for the whole pilot. The speed is unknown until the trial measures it. The run can be stopped and resumed.
5. **One model, one prompt, one run.** After a FAIL, no second model or prompt is tried, because each one is another chance to pass by luck.

## Fixed settings

| Setting | Value | Why |
|---|---|---|
| Thinking | On, at most 2,048 tokens | The question needs weighing. The limit keeps the time bounded |
| Sampling | temperature 0.6, top_p 0.95, top_k 20, min_p 0, presence_penalty 0 | One of the maker's own presets. The other has a presence penalty, which works against JSON keys that repeat |
| Seed | `1000 × repeat + try` | A retry or a second asking must be able to give another answer |
| Context, answer limit | 8,192 and 4,096 tokens | Question, thinking and answer fit |
| Requests at a time | 1 | Memory |
| Server | `127.0.0.1` only, `--offline` | Nothing leaves the computer |

The seed does not promise identical answers on every run of the server. As before, the record of answers is what makes the pilot repeatable.

## Technical trial before the pilot

Five questions from throwaway seed 9900: the first snapshot of `exp_line`, `pow_decay`, `log_square`, `poly_cubic` and `logistic_peak`, noise 1%.

**Only time and format are looked at, never whether the advice is right.** The first setting that meets all three limits is used for the pilot:

| Order | Setting |
|---|---|
| 1 | Thinking up to 2,048 tokens, schema enforced |
| 2 | Thinking up to 2,048 tokens, schema not enforced, format from the question only |
| 3 | No thinking, schema enforced |

- at least 4 of 5 answers valid on the first try
- thinking really happened, for settings 1 and 2
- mean time × 352 is at most 12 hours, which is about 2 minutes per question

Setting 2 exists because it is not confirmed that this server version lets this model think first and still enforces the schema. The number of processor threads (4, 6 or 8) is chosen by speed alone, on the first question.

If no setting meets the limits, stop and report. The chosen setting is written here and committed before the pilot starts.

### Trial result

Server build `b11429-d812350493`, laptop plugged in. Whether the advice was right was not looked at.

| Threads, on question 1 with setting 1 | 4 | 6 | 8 |
|---|---|---|---|
| Seconds | 413 | **369** | 380 |

| Setting, 6 threads | Questions | Valid on first try | Thinking | Mean time | 352 questions |
|---|---|---|---|---|---|
| 1 | 2 | 2 of 2 | 2 of 2 | 392 s | 38.4 hours |
| 2 | 2 | 2 of 2 | 2 of 2 | 391 s | 38.2 hours |
| **3, chosen** | 5 | 5 of 5 | none, as planned | 61 s | **6.0 hours** |

Settings 1 and 2 were stopped after two questions. The time limit allows 613 s for five questions, and two already took 785 s and 781 s, so the other three could not change the outcome.

This server version does let the model think first and still enforces the schema. About 2,240 tokens per answer mean that the thinking ran into its limit of 2,048 every time.

**The pilot therefore tests this model without thinking.** That is the weakest of the three settings, chosen by time alone, and a FAIL must be read that way.

## Changes made while building

- The thinking limit travels in every request (`reasoning_budget_tokens`), not as a server option. The source code of this server version reads it there. It is then part of the record, and the server does not restart between settings.
- `--trial N` asks the first N trial questions, so that thread counts can be timed on one question. It needs a new record file each time, because kept answers would hide the time.
- The record also keeps the thinking text and the seconds of every answer.

## Result: FAIL

Ten development laws, seeds 6300 to 6307, clean data and 1% noise, 320 questions and 32 repeats. Every answer was valid on the first try.

| Who names the hypothesis | Accuracy | Minus chance | 95% interval, laws and seeds resampled |
|---|---|---|---|
| **Model, which decides** | **20.1%** | **+0.1 points** | **−5.8 to +5.9** |
| Fixed rule, same input | 22.9% | +2.9 | −3.9 to +9.7 |
| Best validation score | 30.3% | +10.3 | −3.1 to +26.3 |

The rule was that the whole interval must be above 0. For these ten laws only, with just the seeds resampled, the model gets −2.4 to +2.7: no signal there either. The rule and the scores do not pass this bar either.

- **The model hardly agrees with itself.** Asked the same question twice, it named the same top hypothesis in 41% of 32 cases, and a value moved by 0.85 on average, on a scale from −1 to 1.
- **It often did not choose.** In 217 of 320 answers two or more hypotheses shared the highest advice, and in 21 all five got the same value. Ties count as a share of a correct answer.
- **More rounds did not help:** 23.2% after the first round, 17.0% later. The report shows this split without an interval, so it is only a description.

Log: `results/phase-4-pilot.jsonl`. Every question and answer: `results/phase-4-pilot-answers.jsonl`. Report: `results/phase-4-pilot.txt`. The verdict was recalculated from the log with separate code, and the log matches the raw answers.

**Two interruptions.** The run stopped after 36 answers (a timeout) and after 70 (out of memory). Both came from memory: `llama-server` keeps up to 8 GB of old prompts by default. The last part ran with `--load-mode none --cache-ram 0`, which changes how memory is used, not the model, prompt, seeds or limits. Nobody looked at the accuracy before the end, and no answered question was asked again.

As decided before the run, no second model or prompt is tried after this result.

## What the result can and cannot say

| Result | Meaning | Next step |
|---|---|---|
| PASS | This model sees some signal about the right hypothesis in this input | Plan a free final test that includes it. It needs about 4,600 more answers, so its time must be measured first |
| FAIL | From this input, **this small model** showed no reliable signal | Run the final test without an LLM: `uniform`, `uniform_own`, `softmax`, `rule` |

A FAIL says little about larger models. The pilot also misses weak signals often: in the simulation, a model with a true accuracy of 30% passes only about 31% of the time, and one with 40% about 60% to 86%.

**The test laws stay unused in both cases** until a final test is approved.

## Global Constraints

- Nothing is paid. No request leaves this computer. The only network use is the one approved download.
- The model never sees fitness, ranks, formulas, law names, rounds or spending.
- Tests never start the real server. They use a fake one inside the test.
- The model file is never committed. It goes to `models/`, which is added to `.gitignore`.
- Only a server started for this pilot is stopped, by its process id.
- Reserved seeds 7000–7039 and all test laws are not touched.

## Review Focus

1. The server runs another model than the one planned: the command compares the file's SHA-256 and the path the server reports, and refuses.
2. The server dies or the laptop sleeps during the run: the run stops, a second start resumes, and no missing answer becomes zeros.
3. The answer is cut off at the token limit, or thinking text ends up in the answer: a bad answer, not a crash.
4. An address that is not this computer: refused.
5. An error while the server is still loading: it waits, it does not count a bad answer.

---

### Task 1: Local client

**Files:** Create `src/physlaw/local.py`. Modify `src/physlaw/llm.py`. Test `tests/test_local.py`, `tests/test_llm.py`.

**Produces:**
- `LLMConfig.request(e: Evidence, repeat: int, attempt: int) -> dict`, with today's request moved into it. It ignores the last two arguments.
- `LocalConfig(model_sha256: str, server_build: str, thinking: int = 2048, enforce: bool = True, ...)`, frozen, with the same `request` and `cost` methods. `cost` is always 0.
- `LocalClient(url: str, timeout: float)`, with `messages.create(**request)`. It sends to `/v1/chat/completions` and returns an object with the fields `_problem` and `Advisor` read today: `id`, `model`, `stop_reason`, `content`, `usage`.
- `check_server(url: str, model: Path) -> str`, which returns the build or raises `WrongServer`.

`Advisor` builds its key from `config.request(e, 0, 0)`, the config and `repeat`, so the seed of a retry does not change which question it is.

- [x] Failing tests:
  - `test_paid_request_is_unchanged`: the existing request test still passes, and its key equals a value pinned before the change
  - `test_local_request`: every value in "Fixed settings", the unchanged system prompt, and the added format text at the end
  - `test_retry_and_repeat_use_other_seeds`: seeds 0, 1, 1000, 1001
  - `test_finish_reasons`: `stop` becomes `end_turn`; `length` and anything else become a bad answer
  - `test_thinking_is_not_part_of_the_answer`
  - `test_only_this_computer`: `127.0.0.1` and `localhost` are accepted, every other host raises `ValueError`
  - `test_wrong_model_is_refused`: another hash, and another path reported by the server
  - `test_server_that_is_loading_is_waited_for`: status 503 first, then an answer
  - `test_server_that_stops_ends_the_run_and_it_resumes`: no zeros, and answered questions are not sent again
  - `test_answers_cost_nothing`: `spent()` is 0
- [x] Implement, run the whole suite, commit `add local model client`.

### Task 2: Pilot command without a paid path

**Files:** Modify `src/physlaw/pilot.py`, `.gitignore`. Test `tests/test_pilot.py`.

**Produces:** `python -m physlaw.pilot --seeds ... --jobs N --model FILE --server URL --thinking N [--no-schema] --record FILE --log FILE`, and `--trial N`, which asks the first N trial questions and prints only validity, thinking tokens and time. `--cap` is removed.

- [x] Failing tests:
  - `test_command_cannot_build_the_paid_client`: `_real_client` is never called, also when a key is set in the environment
  - `test_trial_never_shows_the_advice`: the output has no advice and no accuracy, and no pilot seed is used
  - `test_one_request_at_a_time`
  - the existing pilot tests, moved to the fake local server
- [x] Implement, run the whole suite, commit `make the pilot local and free`.

### Task 3: Trial and pilot

- [x] **Stop. Ask the user to approve the download:** file, source and size as above.
- [x] Download, compare the size and the SHA-256. On a mismatch, delete that file and stop.
- [x] Check that at least 4.5 GB of memory is available. If not, stop and ask the user to close programs.
- [x] Start the server:

  `llama-server -m models/Qwen3.5-4B-Q4_K_M.gguf --offline --host 127.0.0.1 --port 8080 -c 8192 -np 1 -ngl 0 -t THREADS`

- [x] Run the trial, choose the setting by the table, record it here, commit.
- [x] **Stop. Report the expected time to the user.** The user first skipped the pilot and later approved it, with the settings above unchanged. It runs after the final test, so its result cannot change that test.
- [x] Recalculate the verdict separately from the log, record it here pass or fail, commit, stop the server.
- [x] **Stop. Report to the user.**

## Left out on purpose

- A second reviewer: stages B and C were just reviewed, and no money is at risk. The pass rule is not touched.
- Repairing the graphics driver, a larger model, comparing several models.
- Tuning the prompt on the trial questions.
