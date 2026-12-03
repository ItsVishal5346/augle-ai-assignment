# Progress and resumption

Work in the workspace root. Check off an execution gate only after inspecting its artifacts. The PDF specifies the graded deliverables. The accompanying engineering brief supplies the project category and supporting requirements.

- [x] Read all three official pages, reconcile the six deliverables and scoring rubric, inspect the empty workspace and runtime.
- [x] Establish an isolated Python 3.13 environment, verify CUDA availability and cache both revision-pinned model checkpoints. The 55-distribution lock resolves in the installed environment and pip check passes.
- [x] Phase 1 integration gate. A live 35-image snapshot produced 74 COCO boxes with zero validation issues. All 17 collection, geometry and dataset tests passed. Six before/after pairs were written. Full collection continues with server-directed rate-limit waits.
- [x] Phase 2 integration gate. The 453,498-parameter detector ran a CUDA epoch and held-out evaluation on that snapshot. Three model/metric tests passed, including backpropagation and checkpoint loading. Pilot files live under ignored `tmp/smoke`.
- [x] Phase 3 integration gate. On the real pilot, Qwen3 1.7B called the small-box tool with thresholds 0.02 and zero, then called the class-distribution tool on the second query. Both final answers matched the measured results after a categorical grounding fix. The first 23 tests passed together.
- [x] Phase 1. Reviewed 152 photographs (115 Commons and 37 Flickr). Grounding DINO produced 301 boxes. COCO custom checks and pycocotools indexed all records with zero errors. Per-image attribution and visual exclusion decisions are saved.
- [x] Phase 2. Trained on 106 original photos, selected epoch 4 on 23 validation images and evaluated the frozen checkpoint on the 23 held-out images. The 25-test suite covers split isolation, batching, encoding, gradients, decoding, metrics and checkpoint resumption.
- [x] Phase 3. Rebuilt the 521-record index and ran both demos against local Qwen3 1.7B. The fraction-only query found two boxes in two images. The distribution query counted one category with 301 annotations. Both transcripts agree with a fresh execution of their Python calls.
- [x] Technical audit. Verified image checksums, schema, splits, checkpoints, event logs, both backend replays, index fingerprint and transcript evidence. The CUDA replay reproduced every recorded held-out metric exactly. The CPU replay matched the independently measured CPU reference. [Machine-readable result](outputs/audit_reports/repository_audit.json)

The manifest is saved after each accepted original. Annotation resumes from per-image caches keyed by source and model settings. Training resumes from the latest checkpoint. Use the README commands to reproduce the reference run in a separate directory.

## Requirement traceability

Each row identifies the implementation and the check used on the reference run. Test files are under `tests/`.

| Requirement | Implementation | Test or inspection and recorded result |
|---|---|---|
| Phase 1.1 · Playwright collection of at least 150 distinct high-resolution images | `collect_and_annotate.py` — `collect`, `candidates`, `flickr_candidates`, `save_candidate` | `test_collection.py` checks image filters and attribution. The manifest holds 152 accepted sources. The audit verifies saved bytes, dimensions, author, license and perceptual-hash distances. |
| Phase 1.2 · Foundation-model annotations | `collect_and_annotate.py` — `annotate`; `review.py` — `sheets` | Real Grounding DINO inference produced 301 boxes. All images have previews. The confidence queue flags 73 images for box review. |
| Phase 1.3 · COCO structure and validation before training | `validation.py` — `validate`, `checked_report`, `summary`; `train.py` — `train` | `test_validation.py` and `test_dataset.py` exercise broken dimensions, boxes and references. pycocotools indexed 152 images and 301 annotations. The validator recorded zero errors. |
| Phase 1.4 · OpenCV resizing, normalization and affine box geometry | `dataset.py` — `letterbox`, `xywh_to_xyxy`, `augmentation`, `transform`, `preview` | `test_geometry.py` checks pixel and box agreement, clipping, area and empty targets. Six before/after examples are saved in `outputs/augmentations/`. |
| Phase 2.1 · Custom PyTorch dataset and batching | `dataset.py` — `ArmDataset`, `collate`; `train.py` — `loader` | `test_dataset.py` exercises variable object counts, empty targets and seeded augmentation. Training used 106 originals and evaluation used two disjoint sets of 23. |
| Reproducible splits before augmentation | `dataset.py` — `split_originals`; `verify_run.py` — `verify` | `test_original_groups_never_leak` tests related originals. The audit reconstructs the split and checks exclusive and exhaustive ID membership. |
| Phase 2.2 · Custom CNN and justification | `detector.py` — `ArmDetector`, `Residual`, `assign`, `decode_boxes`; README architecture table | `test_model.py` exercises output shape, slot collisions, empty frames, gradients and decoding. At 256 square pixels per side the model has 453,498 trainable parameters and two slots in each of 16×16 cells. |
| Phase 2.3 · Manual training, custom loss, scheduling and early stopping | `detector.py` — `detection_loss`; `train.py` — `one_epoch`, `train`, `save_state` | `test_model.py` checks finite losses and gradient flow. `test_resume.py` compares resumed and uninterrupted weights. The real run stopped at epoch 11 after seven epochs without improving on epoch 4. |
| Held-out detection quality and threshold choice | `evaluation.py` — `evaluate_records`; `calibrate.py` — `calibrate` | `test_decode_nms_and_metrics` checks suppression and matching. Official CUDA AP50 was 0.2223 and mAP was 0.0416 against 51 pseudo-labeled boxes. The independent sweep selected confidence 0.45 on validation. |
| Phase 2.4 · Experiment tracking and sample images each epoch | `train.py` — `train`, `curves`; `verify_run.py` — `verify` | TensorBoard stores loss, learning rate, validation metrics, one augmented sample and one validation comparison per epoch. The audit reads event steps alongside the JSONL history and checkpoints. |
| Phase 3.1 · Ingest structured annotations and training metrics, chunk, embed and index | `retrieval.py` — `documents`, `Embedder`, `Store` | `test_vector_store_persistence_and_tool_protocol` checks index persistence. Saved retrieval records identify source files, object IDs or epochs. The final index uses revision-pinned MiniLM embeddings. |
| Phase 3.2 · Natural-language dataset and metrics queries with retrieved context | `llm_auditor.py` — `ask`, `main`; `retrieval.py` — `Store.search` | `test_auditor.py` checks retrieval and the model/tool protocol. Both saved live transcripts include retrieved text with source references, structured results and an answer. |
| Phase 3.3 · Custom Python tools and two distinct live tool-call scenarios | `audit_tools.py` — `AuditData.call`, `training_metrics`; `llm_auditor.py` — `ollama_chat`, `ask` | `test_exact_tools` and `test_training_analysis` check full-dataset statistics. Live small-box and class-distribution queries are saved individually in `outputs/audit_reports/`. |
| Software engineering, platform and dependency reproducibility | `common.py`, `config.yaml`, `.env.example`, `requirements.txt`, command-line entry points | All 25 tests passed. Ruff lint and format checks passed on 21 Python files. Pip reported no broken requirements in the pinned Windows environment. The CPU resume test and CUDA training exercised both devices. |
| Six official files, setup, logged demonstration and explanation | The four requested entry points, `requirements.txt` and `README.md`; supplementary `INTERVIEW.md` | README links to actual logs, weights, images and both transcripts. The interview guide contains 36 questions with answers and a five-minute walkthrough. |

## Interpretation of the results

The weights match their dataset and split fingerprints. At confidence 0.25 both backends recovered 38 of 51 boxes. CPU produced 537 false positives and CUDA produced 536. On image 29499532 one candidate scored 0.250058 on CPU and 0.249993 on CUDA. That difference crosses the reporting cutoff. The audit compares each backend with its own saved counts. At the validation-selected confidence of 0.45, CPU recovered 11 boxes and produced 25 false positives.

The COCO checks establish file integrity and coordinate validity. They cannot establish that each rectangle identifies an arm. Image 50714923 shows a teacher error. The test set is small and uses the same teacher as the training set, so these scores measure agreement with the teacher. Contributor grouping and perceptual hashes reduce leakage risk, but visually distinct photos of the same machine may still cross splits.

## Submission checklist

- [x] Include the six official deliverables, attributed photographs, COCO data, splits, weights, actual epoch history, TensorBoard events and example predictions.
- [x] Include the two local model transcripts, their retrieval index, the technical audit and the test report. The test run emitted 14 Matplotlib/pyparsing deprecation warnings.
- [x] Document setup, reproduction commands, device selection, known limitations and the private-repository handoff. [README](README.md) · [Interview guide](INTERVIEW.md)
- [ ] External submission. Push the reviewed commit to the intended private GitHub repository, invite the evaluator and confirm access. The workspace request covers local preparation. The remote destination and evaluator account are unspecified.
