# PEEK, explained (explainer video)

A 3Blue1Brown-style introduction to **PEEK**, from "PEEK: Context Map as an Orientation Cache for Long-Context LLM Agents" (Zhuohan Gu, Qizheng Zhang, Omar Khattab and Samuel Madden, [arXiv:2605.19932](https://arxiv.org/abs/2605.19932)). It is made with [Manim Community](https://www.manim.community/) and uses a light theme. PEEK builds on recursive language models, the subject of an [earlier video](../rlm) in this repository. The video covers:

- the problem: an agent that answers many questions about one long context learns its layout again on every query;
- what agents already carry from one query to the next (the paper's Fig. 2), and the empty corner PEEK fills;
- the context map: a small cache in the prompt, its five sections, and a real map after one query (Fig. 4);
- the cache policy: a Distiller, a Cartographer and an Evictor, run only for the first few queries;
- what belongs in the map ("cache understanding, not answers"), item tags and the eviction order;
- ideas the authors tried that did not work;
- the setup: an RLM agent, the OOLONG and CL-bench benchmarks, and four baselines;
- the main results, iterations and cost, other models and agents, and ablations;
- fine print;
- a recap.

It runs about 11 minutes (11:22) at 1920×1080, 30 fps.

The rendered video is committed here as [`peek.mp4`](peek.mp4). Re-running `./render.sh` overwrites it.

**What is real and what is schematic.**
- Every number on screen comes from the paper (arXiv v1), as listed below. A few are derived from its tables, and are marked as such on screen and in the table below: the OOLONG averages over three splits, and the shares of PEEK's cost spent on keeping the map, which match the paper's own 6.2–17.9%.
- The opening scene follows the paper's own example (an analyst querying 50,000+ feedback entries, Section 1). The step counts in the agent's runs are illustrative and tagged that way.
- The trajectory in the policy scene is illustrative. So are the six candidates sorted in the "what to cache" scene. They show the rules in the paper's Distiller and Cartographer prompts (Appendix E.3–E.4) and are not output from the paper. The item tags and scores there are illustrative too: the paper says scores are accumulated from the Distiller's tags but doesn't give the rule. The new item `[ps-00009]` paraphrases the record format from Fig. 4.
- The three map entries come from Fig. 4, lightly abridged: a few words are cut from the roadmap and understanding entries, and the screen says "abridged".
- In the "what else" scene, PEEK's +28.2 line is its average gain in Table 1, over the full splits. The other five ideas were measured on a subset of OOLONG (Appendix B.2), so the line gives scale only, and is tagged that way.
- The "± ?" marks in the fine print stand for missing information, not for error bars.

## Story

| Scene | Idea |
|---|---|
| `P01_Hook` | An analyst points an agent at more than 50,000 user feedback entries and asks whether users prefer feature A or B (the paper's example). The corpus is too long to read at once, so the agent explores it step by step. First it orients itself (what's in here, how is it organized), then it works on the question. For the next question about the same corpus, it orients itself all over again. A human analyst would keep notes: a table of contents, key entities and constants, common results (Section 2.2). PEEK gives the agent such notes: a small, fixed-size context map in its prompt, updated from its own runs. |
| `P02_Landscape` | Fig. 2, redrawn. Methods are sorted by whether they manage the agent and its task or the external context, and by whether they actively curate an artifact or passively keep state. Shared chat and history compaction are passive and about the agent. RAG and context offloading or compaction are passive and about the external context. Prompt learning (such as ACE), agent skills, plan caching and semantic caching are active, but about the agent and its task. The active, external-context corner is empty, and that's where the context map goes. |
| `P03_Map` | The cache analogy (Section 3): processor, cache and main memory become the agent, the context map and the external context. The map starts as five headings (Appendix F). The two core sections are the Context Roadmap and Context Understanding. Domain Constants, Parsing Schema and Reusable Results are optional. A real map after one OOLONG query (Fig. 4) records the layout of 388 records, the six answer-type labels and how many records carry each label. The budget is B = 1,024 tokens for every query and context. Unlike a KV cache, the map is curated text, not model states (Appendix A). |
| `P04_Policy` | Algorithm 1. The agent, here an RLM, runs each query with the current map prepended. Its trajectory goes to the Distiller, which writes a diagnosis, tags each map item and proposes cache candidates. The Cartographer turns those into ADD, REPLACE and DELETE edits on items with unique IDs, skipping duplicates. The Evictor enforces the budget. By default the Distiller sees no ground truth or final answer. Updates run for the first m queries and then the map is frozen; every reported variant uses m ≤ 4. |
| `P05_Litmus` | The Distiller's prompt (Appendix E.3) separates orientation work, which transfers to any question, from question-specific work, which rarely does. Every candidate faces its litmus test: "Would a future agent asking a completely different question about this context benefit from knowing this?" Layout, the label set and shared counts pass. Verbatim answers, raw data dumps and advisory rules ("always do X") don't. Each run tags existing items as helpful, harmful, neutral or stale, and the tags add up to a score. Over budget, the lowest scores go first, oldest first on ties. By section, Parsing Schema goes first, then Reusable Results, then Domain Constants, and the Roadmap and Understanding are protected until last (Section 3.2). |
| `P06_WhatElse` | Things the authors tried that did not work (Appendix B.2), as average gain over the plain RLM on a subset of OOLONG. The first 1,024 tokens of the context gain +0.73. Retrieval by the current sub-goal gains +4.92, and severely hurts on some contexts. Top-4 chunks of an ACE-style playbook gain +0.73. Runtime feedback that replaces the map after every step loses 14.86 points. Behavioral instructions such as "do not take shortcuts" gain +5.65, at noticeably higher cost. What works is compact, structured and persistent. |
| `P07_Setup` | PEEK runs on the official RLM (the context is a REPL variable; max_iterations 30, depth 1) with GPT-5-mini. OOLONG: the three hardest of its 10 splits (trec_coarse, agnews, yahoo), scored by exact match, or 0.75^\|y−ŷ\| for numbers. CL-bench: new domain knowledge, rule systems, procedures and laws, up to 12 tasks per context, scored by solving rate and rubric accuracy with a GPT-5.1 judge. The baselines all run on the same RLM: shared chat, RAG, a compaction agent (MemAgent) and ACE. ACE's curator prompt sets the same 1,024-token budget (Appendix E.8). |
| `P08_Results` | Table 1 as a dot plot. PEEK is best on all five metrics: 58.1 vs 48.8 for ACE on TREC-coarse, 57.0 vs 42.0 on Yahoo Topics. Gains are absolute percentage points; on Yahoo the plain RLM scores 23.0 and PEEK adds 34.0. Shared chat changes OOLONG by +1.7, +3.1 and +0.0, and CL-bench by −2.0 and −3.2. ACE on CL-bench: solving rate +6.0, rubric accuracy −1.0. PEEK on CL-bench: solving rate 14 → 26, rubric accuracy 54.5 → 63.4. |
| `P09_Efficiency` | TREC-coarse, from Table 4. Plotting score against total iterations, PEEK uses 378, the plain RLM 394 and ACE 523. Shared chat uses 748, and its input tokens grow from 2.85M to 28.76M. Plotting score against total cost, ACE costs $29.42, 5.8 times PEEK's $5.10, with 12.45M output tokens. Keeping the map costs $0.31, $0.22, $0.43 and $0.31 on the four benchmarks (Tables 4–7). That is 6.2%, 9.4%, 17.9% and 16.7% of PEEK's totals, about two-thirds of it for the Distiller. |
| `P10_Generalize` | Table 2, with OOLONG averaged over the three splits (computed). For the plain agent / + ACE / + PEEK: RLM with GPT-5-mini scores 33.3 / 50.8 / 61.5; RLM with GPT-5.5 39.1 / 66.8 / 76.9; RLM with Qwen3-Coder 42.3 / 46.4 / 59.9; Codex with GPT-5-mini 32.9 / 58.9 / 76.8. On the CL-bench solving rate, ACE lowers it in all three new setups (−6, −2, −6) and PEEK raises it (+6, +4, +4). The GPT-5.5 runs cost $148.84 (plain RLM), $487.39 (PEEK) and $923.44 (ACE) (Section 4.4). |
| `P11_Ablations` | Table 3, as average gain over the plain RLM on OOLONG. No eviction, freezing the map once it reaches B: +18.0. Distiller and Cartographer merged into one call: +20.5. The full policy: +28.2. By budget: 512 tokens +15.5, 1,024 tokens +28.2, 2,048 tokens +20.3. The authors' reading is that having a map matters more than its exact size. |
| `P12_FinePrint` | The paper reports no seeds, repeated runs or error bars. All 15 CL-bench solving rates in Tables 1–2 are even, which is consistent with 50 tasks; that is an inference, since the paper doesn't give the count. If it's right, PEEK's 26% vs ACE's 20% is 13 tasks vs 10. B = 1,024 is an untuned default, and the sweep peaks exactly there. The paper calls RLM + PEEK at 26.0% competitive with leaderboard entries at 16.9–22.2% (Appendix I), but its own plain RLM with GPT-5.5 scores 32.0%, so the setups differ. Cached results such as label counts are the agent's own computations; the paper doesn't measure how often they're wrong (Fig. 4's counts do sum to 388). Retrofitting BrowseComp-Plus, FanOutQA and QuALITY failed (Appendix D), and the authors call for benchmarks with many hard questions about one context. |
| `P13_Recap` | Agents relearn a context's organization on every query. PEEK caches that orientation knowledge in a map of about a thousand tokens; a Distiller, a Cartographer and an Evictor maintain it without labels. Future work (Appendix B.1): adaptive cache sizes, a trained Distiller, and collections of maps used through programs or by parallel agents. End card with the paper and the code. |

`scenes.txt` holds the scene order. `narration.md` lists every caption in order, for a voiceover. Regenerate it with `./make_narration.sh` after editing captions.

Every caption stays on screen long enough to be read aloud at about 155 words per minute. `Explainer.hold()` in `style.py` pauses before the next caption whenever the animation is shorter than the line.

## Facts and where they come from

All references are to [arXiv:2605.19932v1](https://arxiv.org/abs/2605.19932). Scores are percentages; gains are in absolute points (the paper writes them as "%").

| On screen | Source |
|---|---|
| The analyst with a 50k+ feedback corpus; "Do users prefer feature A or B?", "What onboarding complaints appear most often?" | Section 1 |
| A human would keep a table of contents, memos about key entities and constants, a record of inspected regions, and common intermediate results | Section 2.2 |
| The two axes (agent/task state vs external context state; active vs passive) and the methods in each quadrant | Fig. 2, Section 2.1 |
| The cache analogy (fast memory near the processor; also database indexes) | Sections 1 and 3 |
| Not a KV cache: KV-cache methods work on model-internal states and are orthogonal | Section 1, Appendix A |
| The five initial sections and their descriptions | Appendix F, Section 3.1 |
| The roadmap, understanding and reusable-results entries after one query | Fig. 4 |
| B = 1,024 tokens, fixed across queries and experiments, chosen without tuning | Sections 3.2 and 4.5 |
| Algorithm 1: run with the map prepended, then Distiller → Cartographer → Evictor for the first m queries | Algorithm 1, Section 3 |
| Distiller outputs (diagnosis, per-item tags, cache candidates); no ground truth or final answer by default | Section 3.2 |
| Cartographer: ADD, DELETE and REPLACE on items with unique IDs, deduplicated, minimal edit set | Section 3.2, Appendix E.4 |
| Evictor: ascending Distiller-accumulated score, older first on ties; Parsing Schema, then Reusable Results, then Domain Constants; Roadmap and Understanding last | Section 3.2 |
| Every reported variant updates with m ≤ 4; ACE adapts on every query | Section 4.3 |
| Orientation vs question-specific work; the litmus test; do not cache advisory rules or verbatim answers | Appendix E.3 |
| No raw data dumps | Appendix E.4 |
| First 1,024 tokens +0.73; sub-goal retrieval +4.92; retrieval playbook +0.73; runtime feedback −14.86; behavioral instructions +5.65 at higher cost; "compact, structured, and persistent" | Appendix B.2 |
| The RLM setup (context as a REPL variable, max_iterations = 30, max_depth = 1) | Section 4.2, Appendix G.1 |
| OOLONG's three hardest splits and its scoring; CL-bench's task types, up to 12 tasks per context, solving rate and rubric accuracy | Section 4.1 |
| Baselines: shared chat, RAG with text-embedding-3-small, MemAgent with GPT-5.4-nano, ACE | Section 4.2 |
| ACE's curator prompt: "The playbook has a HARD budget of 1024 tokens" | Appendix E.8 |
| All GPT-5-mini scores | Table 1 |
| ACE's tradeoff on CL-bench: solving rate +6.0, rubric accuracy −1.0 | Table 1, Section 4.3 |
| TREC-coarse iterations, tokens and costs; ACE's 12.45M output tokens; ACE at 5.8× PEEK's cost | Table 4, Appendix C |
| Shared chat's input tokens: 2.85M → 28.76M (×10.1) | Appendix C |
| Map maintenance: $0.31, $0.22, $0.43, $0.31; 6.2–17.9% of PEEK's totals; Distiller about two-thirds | Tables 4–7, Appendix C |
| GPT-5.5, Qwen3-Coder-Next and Codex scores (OOLONG averages computed from them) | Table 2 |
| GPT-5.5 run costs: $148.84, $923.44, $487.39 | Section 4.4 |
| No eviction +18.0 (the full policy adds +10.2); monolithic update +20.5 (trails by 7.7); B = 512 / 1,024 / 2,048: +15.5 / +28.2 / +20.3 | Table 3, Section 4.5 |
| CL-bench leaderboard (May 2026): GPT 5.5 (High) 22.2%, GPT 5.4 (xHigh) 21.7%, Claude Opus 4.6 (High) 17.0%, Gemini 3.1 Pro (High) 16.9% | Appendix I (Fig. 6), Section 4.3 |
| BrowseComp-Plus (~7.3 needed of ~800 documents), FanOutQA (1.1% of ~48K question pairs share an evidence page), QuALITY (~5.6K tokens, over 70% for small models) | Appendix D |
| Future work: adaptive cache size, training the Distiller, collections of caches; "many difficult questions about a single book" | Appendix B.1 |

The fine print scene adds four observations of its own, which aren't claims from the paper. No seeds, repeated runs or error bars appear anywhere in the paper. All CL-bench solving rates in Tables 1–2 are even (hence "about 50 tasks", an inference). The paper's plain RLM with GPT-5.5 (32.0%) scores above every leaderboard entry it reproduces. The paper doesn't evaluate whether cached entries are correct.

## Rendering

The requirements are the same as for `../explainer`: Python 3.10+, Manim Community 0.22, LaTeX with `dvisvgm`, Pango/Cairo, the CMU Serif and JetBrains Mono fonts, and ffmpeg. See [`../explainer/README.md`](../explainer/README.md#rendering) for the install commands. NumPy is the only other dependency.

Render everything, 4 scenes in parallel, which writes `peek.mp4`. A scene that collides with another in Manim's LaTeX cache is retried on its own.

```bash
./render.sh
```

Preview one scene quickly:

```bash
manim -ql peek.py P04_Policy
```

`style.py` holds the shared look: the light palette, the caption system (`Explainer.say`), the narration hold and the narration log.

## Credits

- Z. Gu, Q. Zhang, O. Khattab and S. Madden, "PEEK: Context Map as an Orientation Cache for Long-Context LLM Agents", arXiv:2605.19932, 2026. Code: [github.com/zhuohangu/peek](https://github.com/zhuohangu/peek).
- Systems, benchmarks and baselines named on screen, as cited in the paper: recursive language models (RLMs), OpenAI Codex, OOLONG, CL-bench, ACE (Agentic Context Engineering), MemAgent, RAG, GPT-5-mini, GPT-5.5, Qwen3-Coder-Next, BrowseComp-Plus, FanOutQA and QuALITY.
- Related video in this repository: [Recursive Language Models, explained](../rlm).
