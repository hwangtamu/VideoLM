# Recursive Language Models, explained (explainer video)

A 3Blue1Brown-style introduction to **Recursive Language Models (RLMs)**, from "Recursive Language Models" (Alex L. Zhang, Tim Kraska and Omar Khattab, MIT CSAIL, [arXiv:2512.24601](https://arxiv.org/abs/2512.24601)). It is made with [Manim Community](https://www.manim.community/) and uses a light theme. The video covers:

- why a fixed context window and context rot hurt most on information-dense tasks;
- the core idea: the prompt becomes a variable in a Python REPL, and the model writes code that reads it and calls itself on pieces;
- the loop (the paper's Algorithm 1), and the three design choices that separate an RLM from a look-alike agent (Algorithm 2);
- a real trajectory from the paper's appendix;
- results on four long-context benchmarks, recursion depth, scaling to 1M+ tokens, cost, and long reasoning;
- training a small native RLM;
- the limitations the authors report.

It runs about 11 minutes (11:06) at 1920×1080, 30 fps.

The rendered video is committed here as [`rlm.mp4`](rlm.mp4). Re-running `./render.sh` overwrites it.

**What is real and what is schematic.**
- Every number on screen comes from the paper's current arXiv version (v3, 11 May 2026), as listed below.
- Three plots are **redrawn by reading values off the paper's figures**, so their values are approximate and are tagged that way on screen: the score-versus-length curves (Fig. 1), the cost per query at 1M tokens (Fig. 16) and the RL training curve (Fig. 3b).
- The REPL walk-through in the idea scene (a 41M-character book, `part1`/`part2`, `pre`/`post`, "Bob was carrying a flask") is an illustrative example in the spirit of the paper's Fig. 2. It is tagged as such.
- The trajectory scene shows real numbers from the run logged in Appendix E.2 (76,803 characters, 794 lines, 8 labelling sub-calls, 131 users, 8,515 pairs). The code is condensed from that log, not copied line for line.
- The pictures of task complexity (needle, labels, pair grid), the "effective window" bars, the context-rot quality bar and the cost-tail histogram are schematic.

## Story

| Scene | Idea |
|---|---|
| `R01_Hook` | A language model reads its whole prompt through a fixed window, about 272K tokens for GPT-5. Longer prompts don't fit, and even inside the window answers get worse as the prompt grows (context rot). GPT-5 on three tasks from 8K tokens (Fig. 1): needle search holds at 100, OOLONG falls from about 90 to about 30, and OOLONG-Pairs collapses to nearly zero by 33K. The question: can a general-purpose model handle inputs orders of magnitude longer than its window, purely at inference time? |
| `R02_Complexity` | How much of the prompt an answer depends on. S-NIAH needs one line, O(1). OOLONG needs every line labelled and the labels counted, O(N). OOLONG-Pairs needs every qualifying pair, O(N²). So a model's effective window isn't a single number: the denser the task, the sooner it breaks. |
| `R03_Compaction` | Compaction summarizes the context when it fills up, which assumes early details can be forgotten. On OOLONG-Pairs, a GPT-5 compaction agent scores 0.1 F1, the same as GPT-5 alone. Retrieval and coding agents fetch snippets from outside, but every snippet they read lands in the same window. |
| `R04_Idea` | Think of answering a question about a huge archive. An RLM loads the prompt into a Python REPL as a string variable, `context`. The model sees only metadata (type, length, a short prefix), writes code to peek, search and split, and calls `llm_query` on strings its code builds. Each sub-call's answer comes back as a new variable, and `FINAL_VAR` returns one as the response. From outside, a string goes in and a string comes out: an RLM is a drop-in replacement for a language model. |
| `R05_Loop` | Algorithm 1, line by line: start a REPL holding the prompt, add a sub-call function, keep only metadata in the history, then loop: the model writes code, the REPL runs it, and only short metadata about the output is appended. The loop ends when the code sets `Final`. If each turn adds at most *c* tokens to a window of *K*, the root gets about *K/c* turns. But one turn can launch any number of sub-calls in a loop. |
| `R06_Design` | Algorithm 2 is a coding agent with a sub-agent tool. The paper argues the difference lies in three choices. Where the prompt lives: copied into the history (and compacted) versus a handle. Where the answer lives: spoken through a finish action (at most *K* tokens) versus built in the REPL. Where recursion happens: tool calls the model writes out one by one versus a two-line loop that can launch a linear or quadratic number of calls. |
| `R07_Trajectory` | A real run (Appendix E.2): OOLONG-Pairs query 3, a 32K-token prompt, with Qwen3-Coder-480B as the RLM. It probes the prompt (76,803 characters, 794 lines), labels the lines with 8 sub-calls of 100 lines each, groups and filters in plain Python (131 users), and lists all 131 × 130 / 2 = 8,515 pairs in a loop, with no model call. The answer sits in a variable. The footnote: in the logged run, the model then kept re-checking and finally typed an answer itself instead of returning the variable, and it was wrong. |
| `R08_Results` | Table 1 with GPT-5 as the root and GPT-5-mini for sub-calls, on CodeQA, BrowseComp-Plus (1K documents), OOLONG and OOLONG-Pairs. Coding agents that offload the prompt to a file do well on code and document search, and the RLM keeps up. On the dense tasks it pulls ahead: 58.0 F1 on OOLONG-Pairs, where no baseline tops 28.4. Median gains: 26% over compaction, 130% over CodeAct with sub-calls, 13% over Claude Code. On BrowseComp-Plus, a query costs $0.99 on average, against an extrapolated $1.50–$2.75 for GPT-5-mini to read the whole input. |
| `R09_Depth` | Maximum recursion depth 0–3. The REPL alone (depth 0) takes BrowseComp-Plus from 0 to 88. On dense tasks recursion matters: OOLONG goes from 36 to 56 with sub-calls, and OOLONG-Pairs climbs with each level, up to 76.0. With Qwen3-Coder as the root, deeper was not better (17.3, 23.1, 19.0, 21.1), because its code had more syntax errors and sub-RLMs inherit them. |
| `R10_Scaling` | Fig. 1 again, now with RLM(GPT-5): needle search stays at 100, the dense tasks decline far more slowly, and past 2¹⁴ tokens the RLM is consistently ahead. Beyond GPT-5's window it keeps going, out to 1M tokens. Cost follows density: at 1M tokens, about $0.30 per query for S-NIAH, $1.30 for OOLONG and $2.40 for OOLONG-Pairs. One BrowseComp-Plus query over 1,000 documents (8.3M tokens) cost $0.079: a regex search, one sub-call on the promising document, and two more to double-check. |
| `R11_Reasoning` | LongCoT-mini, long chains of interdependent sub-problems. GPT-5.2 solves 38.7%. As an RLM it reaches 50.6, and with decomposition hints, where it extracts a graph of sub-problems and solves each node with a sub-call, 65.6. The same hints given to GPT-5.2 without a REPL lower it to 28.6. |
| `R12_Training` | So far every RLM used a model off the shelf. A sub-call is an ordinary model request, so the new skill is being a good root. The authors ran Qwen3-Coder-480B as an RLM on 750 LongBenchPro tasks (2,250 runs), kept about a thousand trajectories, and fine-tuned Qwen3-8B on each root turn, for 48 H100-hours. RLM-Qwen3-8B beats the untrained RLM(Qwen3-8B) on all four benchmarks, by a median of 28.3%, and runs 3.2–9.6× faster. Separately, Qwen3-4B trained as an RLM with RL on 32K–64K-token, 2-needle MRCRv2 problems scores about 0.98 on the 1M-token, 8-needle split, against about 0.26 for Gemini 3.1 Pro. |
| `R13_Limits` | Sub-calls run one after another, so some runs are very slow. Costs have a tail: the median RLM run is cheaper than the median base-model run, but outliers make the mean higher, and Qwen3-Coder sometimes launched a sub-call per line. Telling a final answer from a thought is brittle (plans returned as answers, `FINAL` vs `FINAL_VAR` mix-ups). And the scaffold needs a capable coder and a good first decomposition. |
| `R14_Recap` | Three ideas: prompt → variable, answer → variable, recursion in code. Reasoning models scaled inference by thinking longer; RLMs scale it by reading recursively. End card with the citation and the code link. |

`scenes.txt` holds the scene order. `narration.md` lists every caption in order, for a voiceover. Regenerate it with `./make_narration.sh` after editing captions.

Every caption stays on screen long enough to be read aloud at about 155 words per minute. `Explainer.hold()` in `style.py` pauses before the next caption whenever the animation is shorter than the line.

## Facts and where they come from

All references are to [arXiv:2512.24601v3](https://arxiv.org/abs/2512.24601).

| On screen | Source |
|---|---|
| GPT-5 and RLM(GPT-5) on S-NIAH, OOLONG and OOLONG-Pairs from 8K to 262K (GPT-5) and 1M tokens (RLM); GPT-5's 272K-token window; "beyond 2¹⁴, the RLM consistently outperforms GPT-5" | Fig. 1 and Section 4 (curves read off the figure) |
| S-NIAH constant, OOLONG linear, OOLONG-Pairs quadratic in the input length | Section 3.1 and its footnote |
| OOLONG-Pairs F1: GPT-5 0.1, compaction agent 0.1 | Table 1 |
| The REPL holding the prompt as a variable, metadata-only history, `llm_query`, `FINAL` / `FINAL_VAR` | Section 2, Fig. 2, Algorithm 1; system prompts in Appendix C.1 |
| The three design choices versus a look-alike agent | Section 2, Algorithm 2 |
| OOLONG-Pairs query 3 with Qwen3-Coder: 76,803 characters, 794 lines, batches of 100, 8 sub-calls, 131 users, 8,515 pairs, the re-checking and the wrong final answer | Appendix E.2 |
| GPT-5 scores: CodeQA / BrowseComp-Plus / OOLONG / OOLONG-Pairs — base 24.0* / 0.0* / 44.0 / 0.1; compaction 58.0 / 70.5 / 46.0 / 0.1; CodeAct + sub-calls 24.0* / 0.0* / 40.0 / 28.4; OpenCode + offloading 64.0 / 94.0 / 52.0 / 4.8; Claude Code (Opus 4.1) + offloading 62.0 / 84.0 / 48.0 / 6.5; RLM depth 1 62.0 / 91.3 / 56.0 / 58.0 | Table 1 |
| Median gains of 26%, 130% and 13% | Abstract (recomputed from Table 1: the 13% is against Claude Code with offloading) |
| $0.99 per BrowseComp-Plus query against $1.50–$2.75 for GPT-5-mini to read 6–11M tokens | Section 4, Observation 1; Table 1 |
| Depths 0–3 with GPT-5: CodeQA 58.0 / 62.0 / 66.0 / 58.0, BrowseComp-Plus 88.0 / 91.3 / 92.0 / 92.0, OOLONG 36.0 / 56.0 / 56.5 / 58.0, OOLONG-Pairs 43.9 / 58.0 / 65.5 / 76.0; Qwen3-Coder on OOLONG-Pairs 17.3 / 23.1 / 19.0 / 21.1 | Table 1 |
| Syntax errors in Qwen3-Coder trajectories propagate to sub-RLMs; the first decomposition matters | Section 5, Fig. 4 |
| Cost per query at 1M tokens (≈$0.30, $1.30, $2.40) | Fig. 16 (read off the figure) |
| BrowseComp-Plus query 74: 1,000 documents, 8.3M tokens, $0.079 | Appendix E.1 |
| LongCoT-mini: GPT-5.2 38.7, RLM(GPT-5.2) 50.6, with decomposition hints 65.6; GPT-5.2 with hints and no REPL 28.6 | Table 2, Table 3, Appendix C.3 |
| RLM-Qwen3-8B training data: 750 LongBenchPro tasks, 2,250 trajectories, 1,072 after filtering, one example per root turn, 48 H100-hours | Appendix A |
| Qwen3-8B / RLM(Qwen3-8B) / RLM-Qwen3-8B: CodeQA 4 / 26 / 32, BrowseComp-Plus 0 / 2 / 14, OOLONG 0 / 24 / 32.04, OOLONG-Pairs 0.07 / 4.26 / 5.17; median gain 28.3% | Fig. 3a; Section 1 |
| Runtime speed-ups of 3.2×, 3.4×, 7.5× and 9.6× | Fig. 6 |
| RL on MRCRv2: 32K–64K tokens, 2 needles, 150 steps; evaluated on the 1M-token, 8-needle split; Gemini 3.1 Pro for reference | Fig. 3b (read off the figure); Appendix A |
| Sequential sub-calls and long runtime tails; median versus mean cost; per-line sub-calls; `FINAL` / `FINAL_VAR` misuse; weak coders struggle | Section 4 (Observation 4), Section 7, Appendix B, Appendix F.2, Appendix A |
| "A new axis of scale" | Section 7, Section 8 |

## Rendering

The requirements are the same as for `../explainer`: Python 3.10+, Manim Community 0.22, LaTeX with `dvisvgm`, Pango/Cairo, the CMU Serif font and ffmpeg. The code panels also use JetBrains Mono. See [`../explainer/README.md`](../explainer/README.md#rendering) for the install commands. NumPy is the only other dependency.

Render everything, 4 scenes in parallel, which writes `rlm.mp4`. A scene that collides with another in Manim's LaTeX cache is retried on its own.

```bash
./render.sh
```

Preview one scene quickly:

```bash
manim -ql rlm.py R04_Idea
```

`style.py` holds the shared look: the light palette, the caption system (`Explainer.say`), the narration hold and the narration log.

## Credits

- A. L. Zhang, T. Kraska and O. Khattab, "Recursive Language Models", arXiv:2512.24601, 2025–2026. Code: [github.com/alexzhang13/rlm](https://github.com/alexzhang13/rlm).
- Benchmarks and baselines named on screen: RULER's S-NIAH, BrowseComp-Plus, OOLONG, OOLONG-Pairs, LongBench-v2 CodeQA, LongCoT-mini, MRCRv2, LongBenchPro, CodeAct, OpenCode and Claude Code, as cited in the paper.
