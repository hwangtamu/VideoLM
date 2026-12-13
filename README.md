# VideoLM

Animated explainers and notes on video understanding with vision-language models, and on related machine-learning papers.

| Folder | What's inside |
|---|---|
| [`explainer/`](explainer) | **Is a higher frame rate always better?** A 3Blue1Brown-style video (9:37) on what raising a VLM's input frame rate gains and loses, and why adaptive sampling makes better use of a fixed token budget. |
| [`vjepa2/`](vjepa2) | **V-JEPA 2, explained.** A companion video (4:12) on Meta's V-JEPA 2: predicting in representation space instead of pixels, the masked-video training recipe, what a frozen encoder can do, and robot planning with an action-conditioned world model. |
| [`drifting/`](drifting) | **Generative modeling via drifting, explained.** A light-theme video (7:40) on Drifting Models (Deng et al., 2026): one-step generation by letting samples drift during training, the attraction–repulsion field and its equilibrium, the regression loss, feature-space drifting and guidance, and results. |
| [`rlm/`](rlm) | **Recursive Language Models, explained.** A light-theme video (11:06) on RLMs (Zhang, Kraska and Khattab): the prompt becomes a variable in a Python REPL, and the model writes code that reads it and calls itself on pieces. It covers the loop and its design choices, a real trajectory, results out to 1M+ tokens, recursion depth, cost, long reasoning, training a native RLM, and limitations. |
| [`thinkjepa/`](thinkjepa) | **ThinkJEPA, explained.** A light-theme video (8:57) on ThinkJEPA (Zhang et al., 2026), where a frozen vision-language model acts as a "thinker" that guides a V-JEPA latent world model. It covers why neither model is enough alone, dual-temporal sampling (a short dense window for the JEPA, a few frames across the whole clip for the VLM), reading the VLM at many depths, FiLM guidance, results on hand-trajectory forecasting, robot pushing and Physion, long rollouts, and a close reading of the tables. |
| [`experiments/PLAN.md`](experiments/PLAN.md) | A protocol for testing the frame-rate video's claims on real Diving48 clips. |
