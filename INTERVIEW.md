# Explaining the project

Imagine a photo of two robotic arms unloading a pallet. The collector saves the picture, its source and the permission under which it can be reused. A text-prompted vision model proposes a rectangle around each arm. Those two rectangles become examples for a smaller model that starts with random weights. If a training image rotates, both rectangles must follow the arms. At evaluation time the model can get credit for each reference arm once. The auditor can then answer questions about the actual labels and logged experiments. A Python function can count every rectangle, while the language model explains the result.

## Questions for a technical discussion

| # | Question | Answer |
|---|---|---|
| 1 | Why use Playwright? | It controls Chromium, navigates live pages, follows pagination and exposes the browser's response and request interfaces. The collector can resume from a manifest when a run stops. |
| 2 | What counts as a usable image? | The saved JPEG must decode, meet both dimension limits, have usable license metadata, pass duplicate screening and survive visual review for subject relevance. |
| 3 | Why keep two hashes? | SHA-256 verifies exact saved bytes. Difference hashing summarizes neighboring grayscale changes and can catch smaller edits. Its Hamming radius is a heuristic. |
| 4 | What if the source throttles requests? | The client respects the retry interval and backs off on transient failures. Each accepted image is written to the manifest before continuing. |
| 5 | Where does attribution live? | In the manifest row keyed by the image ID, including creator, license name, license link when supplied, source page and downloaded URL. |
| 6 | What makes Grounding DINO zero-shot here? | It produces boxes for a text description of a robotic arm without fitting its weights to these collected photos. |
| 7 | What can go wrong with pseudo-labels? | The teacher can miss occluded arms, label a tool head separately or box the wrong object. A student trained on those references may repeat these mistakes. |
| 8 | Why choose one category? | Foreground arm identity is reasonably consistent across photographs. Manufacturer and model identities are often unavailable or visually ambiguous. |
| 9 | Can a single-class detector find several objects? | Yes. Each positive grid slot predicts its own foreground score and box. Category count and object count are independent. |
| 10 | How does a COCO box become corners? | From [x,y,w,h], take [x,y,x+w,y+h]. The right and bottom are continuous boundaries. Area is w×h. |
| 11 | What is letterboxing? | Scale by the smaller of the two side ratios and center the result with padding. The same factor applies on both axes, preserving shape. |
| 12 | Why transform four corners? | After rotation, either original diagonal alone can miss the extrema. Transforming all four corners recovers the rotated rectangle. |
| 13 | Why clip the polygon before taking its enclosing box? | Only part of the rotated object may remain visible. Polygon intersection gives a true visible area and a tight enclosure for that visible part. |
| 14 | Why does a flip involve half a pixel? | The flip maps a box edge x to S−x and a pixel-center index i to S−1−i. Converting between these coordinate systems aligns pixels and edges. |
| 15 | Why group originals before splitting? | Near-identical views crossing the split could reward memorization. Shared hashes and photographic series names establish groups. |
| 16 | Why use a custom collate function? | Image tensors have the same spatial shape and can stack. The number of boxes varies, so targets remain a list of per-image records. |
| 17 | Why two feature resolutions? | The finer map helps locate centers. The coarser map carries wider scene context that helps estimate the extent of a large arm. |
| 18 | Why use residual paths? | An identity path passes activations and gradients around a pair of convolutions. The pair learns a correction to the incoming features. |
| 19 | How is a center assigned? | Divide its position by grid stride and take the containing cell. Within the cell, choose a free size-compatible slot. Log overflow when both slots are occupied. |
| 20 | How does the model predict a valid size? | Sigmoid logits map each normalized width and height to (0,1). Center offsets also stay inside their cell. Inference clips the final corners to the frame. |
| 21 | What does objectness mean? | The slot's estimated foreground score. In a one-class detector it also supplies the score used to rank predicted arms. |
| 22 | Why focal weighting and hard negatives? | Most cells are background. Focal weighting reduces the contribution of easy examples, while mining concentrates the negative mean on the most confusing ones. |
| 23 | Why combine GIoU and Smooth L1? | GIoU measures spatial overlap while penalizing gaps. Smooth L1 gives direct coordinate gradients, including when initial boxes overlap poorly. |
| 24 | What happens when a batch has no objects? | The box terms become differentiable zero terms. Negative objectness still gives a gradient that lowers background confidence. |
| 25 | What does backpropagation do? | It applies the chain rule from the combined loss to each trainable weight. The optimizer then updates parameters using these gradients. |
| 26 | Why AdamW, a scheduler and clipping? | AdamW adapts step sizes and applies decoupled weight decay. The scheduler reduces learning rate when validation loss plateaus. Clipping bounds large gradient norms. |
| 27 | How do you avoid selecting on the test set? | Rank checkpoints by validation mAP with validation loss as a tie-breaker. Evaluate the selected checkpoint on the held-out test fold. |
| 28 | What is IoU? | Intersection area divided by union area. Two identical valid boxes have IoU 1. Disjoint boxes have IoU 0. |
| 29 | How do precision and recall differ? | Precision is the proportion of reported detections matched to reference boxes. Recall is the proportion of references recovered. Both depend on the reporting threshold. |
| 30 | How is AP different from F1? | AP integrates precision across confidence-ranked recall levels. F1 is the harmonic mean of precision and recall at a single operating point. |
| 31 | Why use non-maximum suppression? | Several slots may describe one arm. Keep a high-scoring box and suppress sufficiently overlapping lower-scoring boxes. Nearby real arms can also be suppressed. |
| 32 | What is a sentence embedding? | A vector representing a record's meaning. The tokenizer and encoder process the text, and masked mean pooling combines its non-padding token vectors. |
| 33 | What does FAISS retrieve? | The records with the largest inner products against a normalized query vector. For unit vectors, this equals cosine similarity. |
| 34 | Why does a RAG system still need a counting tool? | A top-k sample can provide an example but cannot establish a population count. A deterministic tool traverses all records using the requested criterion. |
| 35 | How can an evaluator verify real function calling? | Inspect the saved query, model-selected function name, structured arguments, Python result and final answer. Rerun the auditor against Ollama and compare with the deterministic result. |
| 36 | What improvement would you test first? | Independently label a stratified validation subset, especially small or occluded arms. Measure teacher errors and student performance against that human reference. |

## Five-minute demonstration

| Time | Screen | What to say or do |
|---|---|---|
| 0:00–0:35 | README overview and run results | State the task, object category and measured final dataset size. Explain that the held-out scores use machine-generated reference boxes. |
| 0:35–1:15 | Manifest and an annotated multi-arm photo | Follow one source URL and license record to the saved photo, COCO image ID and its boxes. Point to an example of two different arms detected in one frame. |
| 1:15–1:55 | An augmentation pair and a geometry test | Compare the green rectangles across the two views. Explain how the same affine map moves the image and all four corners, then clips the visible polygon. |
| 1:55–2:40 | Detector diagram and training loop | Trace an image through local and context features into two slots per cell. Explain how focal objectness and overlap loss supply gradients to a randomly initialized CNN. |
| 2:40–3:25 | Curves, TensorBoard and held-out prediction pair | Show an actual epoch, sample image and validation score. Give the selected epoch and held-out AP from the logs. Point to one visible hit, miss or false positive. |
| 3:25–4:30 | Audit transcripts or a live `demo` | Ask the 2% box-area question, show its arguments and compare its count with the Python result. Then show the class-distribution call and explain why single-class imbalance is inapplicable. |
| 4:30–5:00 | Final verification and limitations | Show the test outcome and repository audit. Name one leakage safeguard, one limitation of the pseudo-labels and the next experiment you would run. |

The recorded transcripts allow the same explanation when the model is loading. Use the current README and JSON logs for the measured values in this script.
