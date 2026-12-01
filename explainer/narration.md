# Narration script

The on-screen captions, in order. To add a voiceover, read these lines: the animation already pauses long enough for each one.

## 1. A dive (`S1_Hook`)

- *(Only with `DIVING48_CLIP` set: a real clip plays first.)* Below, a stylized diver stands in for clips like this, so that every number is under our control.
- Here is a dive, in real time.
- Blink and you miss it: the flight lasts about a second and a half.
- In Diving48, a model has to name the dive: one of 48 classes.
- Every part of the label describes motion. A single frame shows a pose, not a dive.
- So should a model simply watch at a higher frame rate?

## 2. Frames, tokens and a budget (`S2_Budget`)

- A video model never watches the video itself. It sees frames, sampled from it.
- Each frame is cut into patches, called tokens.
- The model has a fixed budget of tokens, set by its context and compute.
- Double the frame rate, and each frame must make do with half the tokens.
- Double it again, and the diver dissolves into a few blocks.
- Or keep the detail, and watch only one second of the clip.
- A higher frame rate is never free: it is paid for with detail, or with coverage.

## 3. What a higher frame rate buys (`S3_Aliasing`)

- First: what does a higher frame rate buy? Let's sample only the flight.
- At 2 frames per second, the whole flight is three poses.
- Half a turn? One and a half? Two and a half? These frames can't tell them apart.
- At 12 frames per second, each frame is a quarter turn later.
- Now you can follow every turn, and count three and a half.
- Zoom in on the tuck. The diver spins backward, about 3 turns per second.
- Sample at 12 frames per second: a quarter turn between frames.
- At 4 frames per second, each step is ¾ turn backward, which looks like ¼ turn forward.
- A backward spin now looks like a forward one, and the label would change.
- At 3 frames per second, it lands on the same pose every time.
- This is the wagon-wheel effect, and it is why spinning wheels look like they turn backward on film.
- The rule behind all three cases: more than two frames per turn, or you cannot tell which way it spins. *(On screen: f_sample > 2 × f_spin, the Nyquist rate.)*
- How fast does a diver spin? Start with the fall from 10 meters.
- Three and a half turns in that time: about 3 turns per second while tucked.
- So the flight needs more than 6 frames per second, and about 12 to follow it.
- *(On screen: Common video-LLM settings sample 1 to 2 frames per second.)*
- For fast motion, then, a higher frame rate really does help.

## 4. Information is uneven in time (`S4_Uneven`)

- But a clip is not all flight.
- How many frames per second does each moment need? Enough that nothing moves more than about a quarter turn between frames.
- Still moments need almost nothing. The spinning flight needs about twelve.
- Sample everything at the flight's rate, and most of what you pay for is wasted.
- Sample slowly instead, and the take-off and flight are aliased.
- Any constant frame rate is wrong somewhere: too slow for fast moments, or too fast for still ones.
- Now stretch the clip into a full broadcast.
- The waste is the peak rate divided by the average need. The rarer the action, the bigger the waste.

## 5. The bill (`S5_Cost`)

- A higher frame rate also comes with a bill.
- Every frame is decoded and run through the vision encoder, even if it gets merged away later.
- Attention compares every token with every other token.
- Sequences longer than anything seen in training can make a model worse, not better.
- And most of the extra frames add length, not information.
- Maximizing FPS means paying the fastest moment's price for every second.

## 6. Lens 1: redundancy (`S5b_Redundancy`)

- Why do extra frames hurt, and not just cost more? Three lenses: redundancy, attention and the bottleneck.
- What a new frame adds is its difference from the frame before it.
- Standing still, almost nothing changes between frames. Mid-flight, a lot does.
- Treat each frame as catching whatever changed since the last one. The closer the frames, the less each one catches.
- So the information captured levels off at what actually changes: about 25 frames' worth in this clip. The cost does not level off.
- At 12 frames per second you pay for 72 frames and get about 18 frames' worth. The gap is redundancy: tokens paid for that carry nothing new.
- Video codecs already work this way: a frame that barely changed costs almost no bits.
- A uniform sampler pays the same tokens for every frame, new or not.
- Past the rate at which the picture changes, extra frames add tokens, not information.

## 7. Lens 2: attention (`S5c_Attention`)

- Attention hands out a fixed amount of focus across every token in the context.
- The event's share depends on how many tokens it has, and how strongly it stands out from the rest. *(On screen: m = k·e^Δ / (k·e^Δ + N − k).)*
- Double the frame rate uniformly: event and background double together. The share does not move.
- A longer video under the same budget leaves the event fewer tokens, and its share collapses.
- To hold its share, attention must get sharper as the context grows, roughly like the log of its length.
- Past the lengths it was trained on, a model doesn't sharpen enough. Attention flattens out: one cause of context rot.
- Each attention output is a weighted average of what the tokens carry.
- Near-duplicate frames all point the same way. They don't average out: they add up, and drag the output toward the background.
- Uniform sampling can't change the event's share. Moving the budget can.

## 8. The question decides what matters (`S6_Question`)

- What a model should look at also depends on what it is asked.
- Same video, three questions, three different sets of useful frames.
- Put the two together: importance is how fast the picture changes, times how relevant that moment is to the question.
- Uniform sampling ignores both. It spends the same on every second, whatever the video and whatever the question.

## 9. Lens 3: the bottleneck (`S6b_Bottleneck`)

- Sampling and tokenizing form a bottleneck: of everything in the video, only B tokens get through.
- Maximizing the frame rate pushes toward keeping everything about the video. *(On screen: max I(Z; X).)*
- But the answer only needs what is informative about the question. Keep that, drop the rest: the information bottleneck. *(On screen: max I(Z; Y | Q) subject to |Z| ≤ B.)*
- Say the question is: describe the dive. Take-off, flight and entry all matter, to different degrees.
- Picture each part of the clip as a vessel: the deeper it is, the more each frame there tells you.
- Pour in a budget of 16 frames. The most valuable part fills first...
- ...until the next frame would be worth the same wherever it goes. That is water-filling, the optimal allocation.
- Uniform sampling ignores the depths. Maximizing the frame rate fills every vessel to the brim. Adaptive sampling is a cheap way to pour.
- Token merging and pooling inside the model are bottlenecks too. Same rule: squeeze out what is predictable, keep what answers the question.

## 10. Adaptive sampling (`S7_Adaptive`)

- Start from importance: how much each moment matters for the question.
- Add it up over time. The running total climbs fastest where importance is high.
- Split the total into 16 equal shares, and place one frame at each share.
- Where the total climbs fast, the frames bunch up.
- Same budget: 16 frames each.
- Uniform puts 4 of them in the air.
- Adaptive puts 15 there: enough to follow every turn.
- Where does importance come from? A cheap pre-scan: frame differences at low resolution, scene cuts, similarity to the question.

## 11. Four guardrails (`S8_Guardrails`)

- Adaptive sampling can fail in its own ways. Four guardrails help.
- Pure importance can go blind: whole-video questions and surprises need some frames everywhere.
- So mix in a little uniform sampling: a floor under the importance curve.
- A lone frame shows a pose. Motion lives between neighboring frames.
- So spend frames in short bursts: clips, not isolated frames.
- With uneven gaps, the frames alone don't reveal speed.
- Give every frame its timestamp, so the model knows how much time passed.
- A scorer that matches keywords sees 'somersault' all over the flight.
- It can't read 'after', 'before' or 'how many'. Scoring must understand time.
- And it must cost far less than what it saves: score from cheap, low-resolution views.

## 12. Recap (`S9_Recap`)

- A higher frame rate helps only where the video changes fast.
- Elsewhere, extra frames are redundant: they cost tokens and dilute the attention the event gets.
- The best budget puts each frame where it tells you the most about the answer.
- Adaptive sampling approximates that, with a floor, clips, timestamps and a time-aware scorer.
- Not more frames. Better-placed frames.
