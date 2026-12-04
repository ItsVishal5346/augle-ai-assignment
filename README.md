# Industrial robotic arm detection and data auditing

This project follows a licensed photograph from its source page to a COCO box, a training batch, a detector prediction and a natural-language audit answer. It focuses on industrial robotic arms. Each image can contain several arms, and a frame with no accepted detections remains in the dataset. Distinguishing manufacturer or robot model would require labels that the photographs and text prompts do not reliably supply.

```mermaid
flowchart LR
  C[Commons categories and licensed Flickr photos] --> P[Playwright collector]
  P --> M[Images and attribution manifest]
  M --> G[Grounding DINO]
  G --> J[COCO annotations]
  J --> V[Schema and image checks]
  V --> D[Grouped splits and OpenCV]
  D --> T[Randomly initialized grid detector]
  T --> E[Checkpoints, TensorBoard and metrics]
  J --> I[Structured records and MiniLM embeddings]
  E --> I
  I --> F[FAISS retrieval]
  F --> L[Local tool-calling LLM]
  L <--> A[Allowlisted Python statistics]
```

## Recorded end-to-end run

The reference run collected and retained **152 distinct photographs** after visual screening, including 115 from Wikimedia Commons and 37 from Flickr. Grounding DINO produced **301 single-class boxes**. The image checks and pycocotools index passed for all 152 files. The manifest records the source and creator for each retained photo. Seventy-three images entered the confidence review queue. Visual screening assessed image relevance. Individual boxes remain machine-generated labels. [Manifest](data/manifest.json) · [COCO validation](data/annotations/validation.json) · [Dataset summary](data/annotations/summary.json) · [Review queue](outputs/audit_reports/manual_review.json)

The grouped split contained 106 training, 23 validation and 23 test images. Training started from random weights on CUDA and stopped after 11 epochs. Epoch 4 had the best validation mAP of 0.0535. On the 23 held-out images, **AP50 was 0.2223** and **COCO mAP across IoU 0.50–0.95 was 0.0416**. These scores measure agreement with the pseudo-labels. [Epoch history](logs/training_metrics.jsonl) · [Held-out metrics](logs/test_metrics.json) · [Best checkpoint](models/checkpoints/best.pt)

| Held-out operating point | True positives | False positives | Missed boxes | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Preset confidence 0.25 (CUDA) | 38 | 536 | 13 | 0.0662 | 0.7451 | 0.1216 |
| Validation-selected confidence 0.45 (CPU) | 11 | 25 | 40 | 0.3056 | 0.2157 | 0.2529 |

The second row uses the same weights. A separate CPU evaluation selected the highest validation F1 among thresholds 0.25 through 0.95 in steps of 0.05, then applied that threshold to the test set. This reduced false detections substantially at the cost of 27 recovered boxes. The test fold contains 51 reference boxes. [Validation sweep and test result](logs/operating_point.json)

![Training loss and validation detection metrics across the eleven recorded epochs](outputs/curves.png)

![Two labeled arms before and after affine augmentation](outputs/augmentations/3345405.jpg)

The held-out comparison below uses the first four test IDs in split order. Green shows the reference boxes on the left. Orange shows model predictions at 0.45 on the right. The detector misses the welding arm in the first row and places several overlapping boxes around the standing arm in the third. The teacher also makes mistakes. For example, image 50714923 contains a humanoid that the teacher labels alongside the industrial arm. Independently labeling a subset would allow separate estimates of teacher and student error.

![Held-out reference boxes and predictions on four images](outputs/predictions/calibrated.jpg)

### Live audit demonstration

The final FAISS index contains 521 semantic records. Ollama ran Qwen3 1.7B locally. Each transcript includes the retrieved records, model-selected calls, structured arguments, complete tool outputs and the model's final wording.

| User question, abbreviated | Actual native tool calls | Verified answer |
|---|---|---|
| How many boxes cover less than 2% of the image? | `find_small_bounding_boxes(relative_threshold=0.02, absolute_threshold=0)` | Two boxes in two images. Annotation 175 covers 1.024% of its image and annotation 254 covers 1.303%. |
| Is there class imbalance? | `analyze_class_imbalance({})` and `dataset_summary({})` | One category carries all 301 annotations. A comparison of class frequencies is inapplicable. |

Replaying the deterministic tools produces the same outputs. [Small-box transcript](outputs/audit_reports/demo-1.json) · [Class-distribution transcript](outputs/audit_reports/demo-2.json) · [Console log](logs/auditor-console.jsonl)

## Image provenance and annotation

The production dataset includes Commons photographs and Flickr photographs discovered through Openverse. The second source provided alternatives during Commons rate limits. For Flickr, Playwright searches titles and selected manufacturing tags, then checks each candidate's license against structured data on the original photographer's page. Both sources share the same post-download size and hash checks. The visual review log records exclusions. Flickr originals from the same contributor stay in the same split. [Openverse](https://openverse.org/)

The collector uses a headless Chromium browser to navigate paginated MediaWiki category responses. Each response supplies image URLs, page IDs and attribution metadata. It interleaves categories, follows continuation tokens, waits between requests and backs off on transient errors. Change the category list and resolution thresholds in `config.yaml`. The default accepts landscapes and portraits with a long edge of at least 640 pixels and a short edge of at least 480 pixels after processing. Hashes apply to the saved RGB JPEGs. Re-running collection verifies existing checksums and resumes from the manifest.

The collector selects public-domain, CC0, CC BY and CC BY-SA material with identifiable license metadata. The record in `data/manifest.json` gives the creator, credit, license, source page and original URL for each image. Photographs were reoriented, resized when needed and JPEG encoded. Each image and its annotated or augmented views retain the source licensing terms. Refer to its individual file page for detailed attribution and reuse conditions. [Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:Industrial_robots) · [Commons reuse guidance](https://commons.wikimedia.org/wiki/Commons:Reusing_content_outside_Wikimedia)

Grounding DINO receives two phrases for the same category. It returns per-query boxes and scores. The processor maps boxes into source-image pixels, then the labeler clips coordinates, removes non-finite or degenerate boxes and applies class-agnostic NMS to the single class. Empty detections and marginal scores enter `outputs/audit_reports/manual_review.json`. Each preview names the corresponding source image. Cached predictions are bound to both the image checksum and the labeling configuration. [Grounding DINO checkpoint](https://huggingface.co/IDEA-Research/grounding-dino-tiny)

COCO stores continuous pixel-edge rectangles as `[left, top, width, height]`. Each annotation references an image and category, stores the box area in square pixels and sets `iscrowd=0`. This pipeline uses box-only annotations. Validation checks keys, unique IDs, references, actual image dimensions, finite coordinates, boundaries and area equality before building a pycocotools index.

## Geometry

For an original of width W and height H, the scale is s = min(S/W, S/H). Multiplying edge coordinates by s and adding ((S−sW)/2, (S−sH)/2) centers the image in an S×S square. A horizontal reflection maps an edge x to S−x. In training the composition is translation × rotation/scale × reflection × letterbox. Rightmost operations act first. Validation and test use only letterboxing.

Every corner [x,y,1] is transformed by the same affine map. The transformed quadrilateral is intersected with the output square. Its visible polygon area divided by its full transformed area measures visibility. Minima and maxima of the surviving coordinates give the tight axis-aligned box. The target area is its new width times height. Using polygon visibility avoids overcounting empty corners around a rotated object. An image without surviving boxes produces a [0,4] tensor.

OpenCV locates pixel centers at integer coordinates. The image warp therefore uses T(−0.5) × M × T(+0.5), where M acts on image edges. This distinction matters for an exact flip near the border. OpenCV supplies BGR pixels, which the Dataset converts to RGB, changes to channel-first order and scales to [0,1].

## Setup and execution

The reference machine uses Windows, CPython 3.13, a CUDA 12.6 PyTorch wheel and an NVIDIA RTX 3050 Laptop GPU with 4 GiB VRAM. Allow several GB of disk for the environment and checkpoints. Internet is needed to collect new photos or download model files for the first time. In PowerShell, start from the repository root. On Linux/macOS activate with `source .venv/bin/activate` and select the appropriate PyTorch wheel for your platform. The dependency lock records the verified Windows environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0 torchvision==0.23.0
python -m pip install -r requirements.txt
python -m pip check
python -m playwright install chromium
```

For CPU execution on Windows/Linux, select `https://download.pytorch.org/whl/cpu` in the PyTorch installation command and pass `--device cpu` to annotation or training. A system Chrome installation also works with `--channel chrome`. The JSON-formatted YAML configuration permits editing without a separate configuration parser.

```powershell
python collect_and_annotate.py collect --channel chrome
python collect_and_annotate.py collect --source flickr --channel chrome
python review.py --raw
python collect_and_annotate.py annotate
python collect_and_annotate.py validate
python dataset.py
python train.py --run-dir runs/reproduction
python calibrate.py --run-dir runs/reproduction
tensorboard --logdir runs/reproduction/logs/tensorboard
```

The reference run lives at the repository root. A fresh run directory preserves the reference weights and logs. Restart an interrupted run with the same arguments plus `--resume`. To continue to a higher epoch cap, add `--epochs 40`. Early stopping still applies. Use `--size 192 --batch-size 4` on a memory-constrained device. `--target` overrides the collection minimum for a smoke run. `annotate` processes the current manifest as a snapshot. It checks the minimum before loading the model. Already saved images and COCO annotations can be used directly for training.

## Custom detector

The model learns its own convolutional filters. Every residual branch preserves resolution and channel count. Each 3×3 stride-two convolution doubles the spatial step. The 8×8 context map integrates more of the scene, while the 16×16 local map preserves placement detail. Their concatenation supplies both signals to the head. Small kernels share parameters across locations, batch normalization stabilizes activation scale and SiLU supplies a smooth nonlinearity. Identity shortcuts provide a direct gradient path. A single 1×1 head predicts all five values per slot.

| Stage | Operation | Output at 256×256, batch B |
|---|---|---|
| Input | RGB, [0,1] | B×3×256×256 |
| Stem 1 | 3×3 stride 2, BN, SiLU | B×16×128×128 |
| Stem 2 | 3×3 stride 2, BN, SiLU | B×24×64×64 |
| Stem 3 | 3×3 stride 2, then residual pair of 3×3 layers | B×40×32×32 |
| Local | 3×3 stride 2, then residual pair | B×64×16×16 |
| Context | 3×3 stride 2, then residual pair | B×96×8×8 |
| Fusion | Nearest upsample of context, concatenate local features, 3×3 convolution | B×64×16×16 |
| Detection | 1×1 convolution, reshape | B×16×16×2×5 |

```mermaid
flowchart LR
  A[RGB] --> B[Stem 16 / 24 / 40]
  B --> C[Local 64]
  C --> D[Context 96]
  D --> U[Upsample]
  C --> F[Concatenate and fuse]
  U --> F
  F --> H[Two objectness and box slots per cell]
```

There are **453,498 trainable parameters**. A slot predicts (o, tx, ty, tw, th). Objectness is sigmoid(o). For grid location (j,i) on a G×G grid, center coordinates are ((j+sigmoid(tx))/G, (i+sigmoid(ty))/G). Normalized width and height are sigmoid(tw) and sigmoid(th). Subtracting and adding half the size gives the corners. Boxes remain differentiable during loss calculation. Inference clips to the frame, discards degenerate boxes and uses IoU 0.5 NMS, retaining at most 100 detections per image.

The center selects a grid cell. Inside it, smaller objects choose a slot first. The preferred slot minimizes the difference between the square root of normalized area and its initial size prior (0.22 or 0.60). The second slot can accept another center. Additional centers in a full cell are counted in `unassigned_boxes`. The priors guide assignment and initialization. Both sizes remain fully learnable.

### Loss, optimization and evaluation

L = Lobj + 2·Lgiou + LsmoothL1. Focal-weighted binary cross entropy uses exponent two and separate positive and negative means. Negative mining retains the highest-loss min(Nneg, max(16, 3·Npos)) examples. Mining limits the contribution of easy background cells. The positive box terms combine generalized IoU, which provides a signal for disjoint boxes, and Smooth L1 on normalized corners with transition 0.05. A weight of two emphasizes overlap, the evaluation quantity. Empty batches still train objectness and contribute zero box loss. Objectness also supplies the single foreground class score.

The loop clears gradients, computes the forward pass and loss, backpropagates, clips total gradient norm at five and updates weights with AdamW. Decoupled weight decay regularizes a small dataset. A plateau in validation loss reduces the learning rate. Checkpoint selection maximizes validation COCO mAP over IoU 0.50 through 0.95, breaking ties with lower validation loss. The patience counter follows this same ordering. A checkpoint includes optimizer, scheduler, epoch history, best weights and the dataset/configuration fingerprint. Shuffling and augmentations are seeded by epoch so resumption reconstructs the next epoch's inputs.

Original photos are split before augmentation. Shared exact hashes, perceptual hashes within five bits, and matching normalized photo series names form transitive groups. Group allocation targets 70/15/15, so exact ratios depend on group sizes. The test split is evaluated using the selected validation checkpoint. Standard pycocotools AP ranks scores down to 0.001, uses 101 recall levels and limits detections to 100 per image. Precision, recall and F1 use a fixed score of 0.25, descending scores, IoU ≥0.50 and one-to-one matching. Matched IoU averages true positives and is null when none match. Reference boxes are machine-generated and can contain systematic label errors.

## Local RAG auditor

Install Ollama and start the service. Set environment variables in the shell if the host or model differs from the defaults shown in `.env.example`. A local server needs no API key. A configured authenticated endpoint can read `OLLAMA_API_KEY` from the environment.

```powershell
ollama pull qwen3:1.7b
python llm_auditor.py index
python llm_auditor.py demo
python llm_auditor.py ask "Which epoch had the best validation mAP?"
python llm_auditor.py interactive
```

For a different training run, append `--run-dir runs/reproduction`. The auditor reads COCO image and annotation records with their IDs, category, box, source dimensions and confidence. It also reads the validation report, dataset statistics, epoch records, configuration and test metrics. It uses the official MiniLM tokenizer and checkpoint, attention-masked mean pooling and L2 normalization. FAISS inner product of unit vectors gives cosine similarity. The on-disk index and document metadata are fingerprinted against their inputs. A changed log or annotation rebuilds the index. `--top-k` controls retrieval depth. [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

Ollama receives the question, retrieved records and five JSON tool schemas. The model can request tools by name with structured arguments. The executor checks its allowlist, types and ranges, computes over the entire data snapshot, and returns a tool-role message. Another model turn produces the response. A bounded loop checks numerical claims against the available evidence and stores a trace of retrieval, calls, arguments, full results and the answer. Large matching lists are sampled in the model context. The transcript retains the complete result. Numerical checks cannot detect every semantically incorrect conclusion, so inspect the trace for consequential decisions. [Ollama tool calling](https://docs.ollama.com/capabilities/tool-calling)

| Question | Deterministic operation |
|---|---|
| How many boxes cover under 2% of the image? | Recompute box width × height and divide by source image area. |
| Are the categories imbalanced? | Count every category, including categories with zero labels. |
| Which annotations are invalid? | Report failed checks with image and annotation IDs. |
| Does validation loss rise as training loss falls? | Compare successive logged epochs and list divergent epochs. |
| How many images have any detections? | Compute coverage from unique annotated image IDs. |

## Repository guide

| Path | Contents |
|---|---|
| `collect_and_annotate.py`, `validation.py`, `review.py` | Browser collection, pseudo-labeling, COCO checks and review sheets |
| `dataset.py` | Geometry, grouped splits, tensor samples and variable-length collation |
| `train.py`, `detector.py`, `evaluation.py` | CNN, training loop, checkpoints, curves and metric calculation |
| `llm_auditor.py`, `retrieval.py`, `audit_tools.py` | Local agent, embeddings, vector index and exact statistics |
| `data/` | Raw photos, attribution, exclusions, COCO records, validation and split IDs |
| `models/checkpoints/`, `logs/`, `outputs/` | Weights, TensorBoard events, JSONL history, visualizations and audit transcripts |
| `tests/`, `PROGRESS.md`, `INTERVIEW.md` | Regression tests, technical audit checklist, discussion guide and demo script |

## Tests and troubleshooting

The saved audit covers the dataset fingerprints, split membership, epoch history, TensorBoard events, held-out predictions, vector index and live tool results. One candidate crossed the 0.25 cutoff between CPU and CUDA. Both backends recovered the same 38 reference boxes. [Repository audit](outputs/audit_reports/repository_audit.json) · [Test output](logs/tests.txt) · [Requirement traceability and checklist](PROGRESS.md) · [Interview and demonstration guide](INTERVIEW.md)

```powershell
python -m pytest -q --basetemp=tmp/pytest-run
ruff check .
ruff format --check .
python -m pip check
python verify_run.py
```

- **Pytest access denied on Windows.** Run the test command above from the repository root. It uses the ignored `tmp/pytest-run` directory instead of the Windows user Temp folder. Pytest replaces that dedicated directory each run.
- **Browser unavailable.** Install Chromium or select an installed Chrome/Edge channel. A Commons HTTP 429 includes a retry interval. Let the collector wait. Manifest checks make a later restart safe.
- **Model download unavailable.** Cache the pinned Hugging Face revision on a connected machine or place its tokenizer, processor/configuration and safetensors under `.cache/<revision>/`. Keep MiniLM's pooling configuration with the model. Both inference paths also support the normal Hugging Face cache.
- **GPU memory pressure.** Run labeling, training and LLM inference sequentially. Use a smaller training batch or `--device cpu`.
- **Dataset changed after checkpoint.** Use a fresh run directory. The fingerprint binds a checkpoint to its exact labels, original groups and model settings.
- **Ollama connection error.** Confirm `ollama list` shows the selected tool-capable model and that `OLLAMA_HOST` points to the running service. Saved traces can be read without running the model.

## Submission

Use a private GitHub repository. Include the source, lock, collected dataset with attribution, run evidence and reference weights. Exclude virtual environments, download caches and secrets. After pushing, use the repository's **Settings → Collaborators → Add people** and invite the evaluator's supplied GitHub account. Confirm the invitation or acceptance in repository settings. [GitHub collaborator instructions](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/repository-access-and-collaboration/inviting-collaborators-to-a-personal-repository)
