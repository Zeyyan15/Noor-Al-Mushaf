# Project review findings (2026-12-25)

Status: review record, documentation only. No code was changed for this review.

This review checked the actual source code, not just the documents. Every statement below points to the file it rests on. A feature counts as "implemented" only if code exists and runs in the application. An interface, a plan or a document doesn't count.

New findings should be added to §5 with the next F-number.

## 1. Implementation status (verified in code)

### 1.1 Working end to end (with the scripted provider in TEST MODE)

| Area | Milestone | Code | Notes |
|---|---|---|---|
| Quran content API | A2 | `backend/app/api/v1/content.py`, `backend/app/services/quran_content.py` | Serves the frozen Tanzil text for the supported Surahs and Juz 30 |
| Quran reader and passage/Surah selection | A3, A8 follow-up | `frontend/src/reader/` | RTL, stable word IDs and positions on every word |
| Text aligner and word tracker | A4 | `ml/tracking/text_aligner.py`, `word_tracker.py`, `identical_ayahs.py` | Includes the D-027 rules for the six identical-Ayah pairs |
| Microphone capture | A5 | `frontend/src/audio/` | 16 kHz mono PCM16 big-endian, 0.5 s chunks, pause releases the microphone |
| Session and audio chunk API | A6 | `backend/app/api/v1/recitation.py`, `backend/app/services/recitation_sessions.py`, `audio_wire.py` | In memory only; audio is never stored or logged |
| Scripted provider | A7 | `backend/app/services/scripted_provider.py`, `provider_registry.py` | Follows a prepared script. It does **not** listen to the user |
| Live highlighting | A8 | `frontend/src/recitation/liveHighlight.ts`, `RecitationPanel.tsx` | Only `POSITION_AVAILABLE` moves the highlight |
| Error handling and recovery | A10, D-037 | `backend/app/api/v1/errors.py`, `frontend/src/recitation/recitationController.ts` | Structured errors, safe recovery |
| Preferences and optional progress | A11 | `backend/app/api/v1/storage.py`, `backend/app/services/user_storage.py`, `backend/app/db/`, `frontend/src/settings/` | PostgreSQL 17.6, opt-in, 90-day retention |

### 1.2 Partly implemented

| Area | What exists | What is missing |
|---|---|---|
| Speech recognition | The provider interface and registry (`ml/tracking/contracts.py`, `provider_registry.py`) | Any real recogniser. `PROVIDER_FACTORIES` holds only the scripted provider. A9 is blocked at the licensing gate |
| Recitation events | `word_tracker.py` emits `RESTART`, `SKIP_DETECTED`, `LOW_MATCH_WORD`, `AMBIGUITY_RESOLVED`; the API passes them on in `TrackingUpdate.events` | The events are flags only, with no word IDs. No frontend component reads them |

### 1.3 Prepared but not connected to the application

| Area | Code | State |
|---|---|---|
| Letter units, CTC targets, frame-probability aligner, metrics, evaluation inputs (S1–S5) | `ml/acoustic/` | Tested with synthetic data only. Not imported by the backend, the frontend or `ml/tracking` |
| Muaalem adapter and reciter split | `ml/data/mualem_adapter.py`, `mualem_split.py` | Metadata outputs exist; licensing NOT APPROVED |
| Evaluation protocol (S6), storage and privacy plan (S7) | `docs/` | Documents only |

### 1.4 Planned or not started

- A real acoustic model (E0–E4). No ML runtime is installed: torch, transformers, torchaudio and librosa are absent (`requirements-ml.txt` says to install them "only when the ML phase begins").
- Evaluation code for the S6 headline metric (S6 §14 gaps), manual word references, and the scoring-time schedule.
- Mistake highlighting and display of the correct word.
- Reference-Qari comparison (see §3).
- Pronunciation and Tajweed feedback (FR-07/08), gated by D-007.
- Quran audio playback and memorisation (FR-09/10/13), retrieval (FR-14/15), Urdu voice commands (FR-17): deferred under D-031.
- Reading-history screen (FR-19): left out of A11 by decision.

## 2. What Muaalem processing would involve

All of the metadata work is done. Everything that touches audio is blocked until permission is granted (D-029, "INVESTIGATE — NOT APPROVED").

| Step | What it does | Why | Output | Time on this laptop | Status |
|---|---|---|---|---|---|
| M1 Metadata, split and evaluation inputs | Reads the text metadata, assigns reciters to splits, builds the S5 records | Fixes the train/validation/test split before any audio is used | `data/processed/muaalem/*.jsonl`, the S5 report (digest `4d63a376…`) | about 2.5 min for the S5 pass | **Done** |
| M2 Shard locator | Records which shard and row holds each clip | The manifest can't currently find a clip's audio | A locator file per split | Reading shards: unmeasured. Downloading the validation and test shards took hours per Mushaf in the earlier pass | Blocked (needs permission) |
| M3 Audio checks | Confirms format, duration and hash per clip | Catches corrupt or mismatched clips before evaluation | A per-clip check file | Unmeasured | Blocked |
| M4 Manual word references | People mark the correct word at each scoring time | The only basis for the 85% headline (S6, D-040) | Annotation files | Depends on annotators; the size isn't decided (S6 Q8) | Blocked (needs permission and the scoring schedule, Q1a) |
| M5 E0 evaluation | Runs an off-the-shelf model on validation and test audio | The first real measurement | Metrics tables per S6 | Unmeasured; CPU speed on the i5-6300U is unknown | Blocked (no approved checkpoint, no ML runtime) |
| M6 E1 training | Fine-tunes a letter-based CTC model | The project's own model | Model checkpoint, metrics | Not feasible on this laptop; needs a cloud GPU (D-032 pending) | Blocked |

For scale: the earlier full verification pass over all 211 shards (97.3 GB) took about 2.5 days of wall-clock time, of which 8.6 h was downloading (`docs/MUALEM_SCHEMA_ANALYSIS.md` §11). Validation audio is about 10.4 GB and test audio about 13.3 GB, more than the 8.9 GB free on C:.

What processing would achieve: a measured E0 baseline, then (after training) a real recogniser that can replace the scripted provider. It would **not** by itself give mistake detection or Qari comparison (§3, §4).

## 3. Reference-Qari comparison

**It is not implemented anywhere.** A search of `backend/`, `ml/` and `frontend/` for Qari, reference audio, DTW, MFCC or recitation comparison finds nothing.

The project's design compares the user's audio with the **canonical Tanzil text**, not with a Qari's recording:

    user audio → recogniser → letters/words → constrained alignment against the passage text → word position

The design document assessed comparing against a reference recording (approach H, dynamic time warping) and did not propose it: it needs reference audio with rights and word timings, and it is sensitive to differences in voice, pace and maqam between the user and the Qari.

**Does Muaalem fit this feature?** Partly at best:
- It does contain expert recitations: 27 Mushafs by 22 reciters.
- It has no word timings (`word_timing` is null everywhere), so it can't show which part of a Qari's recording matches each word.
- It contains no learner recitations and no mistake labels, because all its reciters are experts.
- It has phoneme strings and articulation attributes (`phonemes`, `sifat`), but no timings for them.
- Its licence and recording rights are unresolved, so it can't be used at all yet.

## 4. Mistake detection: what is possible and what isn't

| Mistake | Can the current design detect it? | How |
|---|---|---|
| Skipped word or Ayah | Yes, once a real recogniser exists | The tracker already raises `SKIP_DETECTED`; it needs to say which words |
| Repetition or restart | Yes | `RESTART` exists; same gap |
| Wrong word (substitution) | Partly | `LOW_MATCH_WORD` marks a weak match. It can't tell a wrong word from poor recognition |
| Pronunciation or Tajweed mistake | **No** | Not implemented, and D-007 forbids such claims without qualified validation |

**Wrong word versus mispronounced word.** The current text-based approach can't reliably tell them apart: both look like a weak match. Separating them would need a different mechanism, such as phoneme-level scoring against the expected pronunciation, plus learner recordings labelled by qualified teachers. That is research beyond E0–E4 and stays gated by D-007 and FR-07/08.

The existing aligner and tracker can support skip, repeat and wrong-word indications. Pronunciation comparison would need a separate component.

## 5. Findings register

| ID | What is wrong or missing | Why it matters | How to fix | Where |
|---|---|---|---|---|
| F-01 | No real recogniser; only the scripted provider | The app cannot follow a real person's recitation | Resolve the A9 licensing gate, choose a checkpoint, add a provider behind the existing interface | `backend/app/services/provider_registry.py`, new provider module |
| F-02 | The S3 frame-probability aligner is not connected | A CTC model's output can't reach the tracker | After E0 is approved, add a provider path that sends frame probabilities to `ml/acoustic/posterior_aligner.py` | `recitation_sessions.py`, `ml/acoustic/` |
| F-03 | No ML runtime installed | No model can run | Install `requirements-ml.txt` when Phase 2 execution is approved (needs your approval; disk space is tight) | `requirements-ml.txt`, `pyproject.toml` |
| F-04 | Tracking events carry no word IDs | The UI can't show which word was skipped or weak | Add optional word IDs and positions to events (an A1 contract change, needs approval) | `ml/tracking/contracts.py`, `word_tracker.py`, `backend/app/api/v1/schemas.py`, `frontend/src/api/contracts.ts` |
| F-05 | The frontend ignores events | No mistake highlighting, no correct-word display | Add a mistake layer to the reader, testable with the scripted provider | `frontend/src/recitation/`, `frontend/src/reader/` |
| F-06 | The scripted provider doesn't produce mistake scenarios for the UI | Mistake highlighting can't be shown or tested before a real model | Add scripted skip, repeat and wrong-word scenarios (they exist in tests) to the demo scripts | `backend/app/services/scripted_provider.py` |
| F-07 | No reference-Qari comparison | The intended product feature doesn't exist | Decide whether it's in FYP scope. It needs reference audio with rights and word timings, and a comparison design | New decision; new module |
| F-08 | No pronunciation or Tajweed detection | Must not be claimed (D-007) | Treat as future research with qualified validation | FR-07/08 |
| F-09 | No word timings in Muaalem | No dataset-based word reference or Qari word alignment | Manual annotation (S6 Q8) after permission | Annotation plan |
| F-10 | No shard locator in the manifest | Audio for a clip can't be found | Build it after permission (M2) | New tool under `ml/data/` |
| F-11 | No evaluation code for the headline metric | No result can be computed | Implement S6 §14 once the scoring schedule (Q1a) and near tolerance (Q15) are decided | `ml/acoustic/` |
| F-12 | A 73.4 MB partial download remains | Contains unapproved audio bytes | Delete it if you approve (S7 Q1) | `data/raw/muaalem/.../.cache/huggingface/download/moshaf_5.0/` |
| F-13 | 3.65 GB of retained audio, including all four test reciters | Unapproved audio on disk | Your decision under S7 Q1 | `data/raw/muaalem/muaalem-annotated-v3/` |
| F-14 | Storage is too small for validation and test audio | M2–M5 can't run locally as is | Decide storage under S7 Q6 and D-032 | — |
| F-15 | The SRS accuracy wording doesn't match the D-040 metric | The final requirement isn't fully aligned with the SRS | Settle S6 Q14 | SRS, `docs/S6_EVALUATION_PROTOCOL.md` |
| F-16 | Manual A12 checks still pending | Phase 1 can't be closed | Complete the checklist | `docs/A12_MANUAL_VERIFICATION.md` |
| F-17 | Five controls below the 24 px touch-target minimum | Hard to tap on a phone | Your decision on F-M1 | `frontend/src/settings/settings.css`, `frontend/src/reader/reader.css` |

## 6. Status check (2026-12-25, later the same day)

A verification of "the completed mistake-highlighting implementation" was requested. **That implementation does not exist.** The review in §1–§5 ended by asking for approval of the A1 contract change F-04 needs, and no approval was given, so nothing was built. Checked in the code:

- `TrackingEvent` in `ml/tracking/vocabulary.py` is still a plain list of flags; `TrackingUpdate.events` in `ml/tracking/contracts.py` and `backend/app/api/v1/schemas.py` carries no word IDs, affected word or expected word.
- No frontend file reads `events` (`frontend/src/recitation/`, `frontend/src/reader/`); nothing shows mistakes or corrections.
- `backend/app/services/scripted_provider.py` has no mistake scenarios for the demo.
- No source file under `backend/`, `ml/` or `frontend/src/` changed after this document was written.

Baseline tests at this check: Python 1,168 passed (D-027 tests 152 passed), frontend 287 passed, TypeScript check clean.

| ID | Description | Impact | Affected files | Recommended fix | Status |
|---|---|---|---|---|---|
| F-04 | Events carry no word IDs | No affected or expected word available | `ml/tracking/vocabulary.py`, `contracts.py`, `word_tracker.py`, `backend/app/api/v1/schemas.py`, `frontend/src/api/contracts.ts` | Add optional word fields to events (A1 change) | **Open, not started; awaiting approval** |
| F-05 | Frontend ignores events | No mistake or correction display | `frontend/src/recitation/`, `frontend/src/reader/` | Mistake layer in the reader | **Open, not started** (depends on F-04) |
| F-06 | No scripted mistake scenarios in the demo | Feature can't be shown in TEST MODE | `backend/app/services/scripted_provider.py` | Add skip, restart and weak-match scripts | **Open, not started** |
| F-18 | Mistake highlighting was believed to be implemented | Risk of reporting an unbuilt feature as done | `docs/PROJECT_STATE.md` | Keep F-04–F-06 marked not started until built and verified | Recorded |

The remaining entries F-01–F-03 and F-07–F-17 are unchanged and open. Duplicate or stale mistake highlights, wrong-position events and passage-switching problems with mistake display can't be reviewed until the feature exists; they become acceptance tests for it.

## 7. Mistake marks implemented (2026-12-25, D-041)

F-04 to F-06 were built after the user approved the A1 contract change. Details are in `docs/PHASE1_APPLICATION_PLAN.md` §6.9. Everything below was verified with the scripted provider in TEST MODE only; no real recitation was involved.

Verified:
- Skip, restart and weak-match events carry stable word IDs, checked against the frozen passage map on the server and again in the reader.
- The expected (correct) word is available for every mark; what was actually said is never carried, because the tracker doesn't know it reliably.
- Both scripts produce exactly the expected marks through the real HTTP pipeline: Al-Fatiha (unclear 1:4:1, not heard 1:5:2, went back 1:6:3 → 1:6:1) and Juz 30 (went back 112:4:5 → 112:4:2, not heard 113:2:3, unclear 114:5:2).
- No status, position or D-027 outcome changed: the 152 D-027 tests pass unchanged, and 12 new tests (all six pairs, both copies) check that an unresolved copy carries no detail and no detail ever names the wrong copy.
- Late, duplicate, out-of-order and rejected answers add no marks; a new session, a passage switch or a retired session shows none.

Updated status:

| ID | Status |
|---|---|
| F-04 | **Done, awaiting review** (D-041) |
| F-05 | **Done, awaiting review**; manual browser check pending |
| F-06 | **Done, awaiting review**: `fatiha_mistake_marks`, `juz30_mistake_marks` |
| F-18 | Closed: the feature now exists and is verified by automated tests |

New findings from reviewing the implementation:

| ID | Description | Impact | Affected files | Recommended fix | Status |
|---|---|---|---|---|---|
| F-19 | A `RESTART` detail names the newly confirmed word after going back, not the exact word where the reciter restarted (the aligner doesn't pass the restart's first word to the tracker) | "Went back to" can name a later word than the one recitation actually restarted from | `ml/tracking/text_aligner.py`, `contracts.py` (`AlignmentCandidate`) | Add the restart's first position to `AlignmentCandidate` (an A4 aligner change; needs approval) | Open |
| F-20 | A restart clears marks from that newly confirmed word onwards, so a mark on a word between the true restart point and that word can stay | A word that was re-read correctly may keep an old mark | `frontend/src/recitation/mistakeMarks.ts` | Fix F-19 first, then clear from the true restart point | Open (minor) |
| F-21 | Marks appear only when a position is confirmed. A wrong word followed by fewer than two matching words (e.g. at the end of a passage), or inside an unresolved D-027 copy, gets no mark | Some mistakes are never marked | `ml/tracking/word_tracker.py` (resync rule), D-027 | By design: marking needs the same evidence as confirming. Document for users; revisit after real-provider tuning | Accepted limitation |
| F-22 | Starting partway into a passage is not marked as skipping the earlier words | Intended, but users might expect it | `word_tracker.py` | None now; a "words not read" summary at the end of a session would be a separate feature | Accepted limitation |
| F-23 | An unclear match can be a wrong word or a recognition error; the system can't tell which | Marks must not be presented as proven mistakes | UI wording in `QuranReader.tsx` | Wording already says "Unclear match" and "not a pronunciation or Tajweed check"; keep it | Mitigated |
| F-24 | With a real recogniser, untuned thresholds may produce many false "not heard" and "unclear" marks | Could mislead users once real recognition exists | `word_tracker.py` thresholds, A9 | Measure false-mark rates on validation audio (S6) before showing marks with a real provider | Open (blocked by A9) |
| F-25 | Marks aren't saved with reading progress, and the list can't jump to a marked word | Marks vanish after a new session; long passages need scrolling | `frontend/src/settings/`, `QuranReader.tsx` | Saving marks would need a new privacy decision (D-038 allows positions only). A "go to word" button is a small UI addition | Open (decision needed for saving) |
| F-26 | The browser check of the marks hasn't been done | Visual problems (underline over diacritics, phone width, contrast theme) are untested | `frontend/src/reader/reader.css` | Manual check with `RECITATION_SCRIPT=fatiha_mistake_marks` | In progress (see §8) |

## 8. F-26 browser check: progress log (2026-12-25)

Kept separate by kind of evidence. Nothing here is marked passed without the evidence named.

| Step | What was checked | Evidence | Result |
|---|---|---|---|
| 1 | Backend and frontend start; reader loads | User report, plus `/health`, page and proxy all answering 200 | Pass |
| 2 | Al-Fatiha with `fatiha_mistake_marks`: TEST MODE shown, highlight moves, list shows 1:4:1, 1:5:2 and 1:6:3 → 1:6:1 | User's manual browser check | Pass (manual) |
| 3 | Underline style and word for each mark | Headless Chrome render (see below) | Rendered correctly in headless Chrome; **manual visual confirmation pending** for all three marks |
| 4–8 | Juz 30 script, passage switching, new session, Stop, desktop and phone width | Not yet performed | Pending |

**Step 3, headless Chrome evidence.**
- **Setup:** the A12 DevTools driver (`backend/tools/a12_browser_check.py`, no new package) drove the real production build (`frontend/dist`), with a synthetic 440 Hz tone as the microphone. It ran against a separate backend on port 8110 with `RECITATION_SCRIPT=fatiha_mistake_marks`, behind a same-origin proxy on port 5190. The user's servers on 8000 and 5173 were not touched.
- **Output:** screenshots and `report.json` are in `reports/f26/fatiha_marks_20261225T172825Z/` (`reports/` is gitignored).
- **What the screenshots and computed styles showed:**
  - **Unclear match, 1:4:1 (مَـٰلِكِ, position 10):** a dark-red (`rgb(180, 35, 24)`) double line, 3px, under that word only. The kasra under its last letter sits clear of the line.
  - **Not heard, 1:5:2 (نَعْبُدُ, position 14):** an orange (`rgb(188, 76, 0)`) dashed line, 3px, under that word only.
  - **Went back, 1:6:1 (ٱهْدِنَا, position 17):** a blue (`rgb(9, 105, 218)`) dotted line, 3px. 1:6:3 (ٱلْمُسْتَقِيمَ) has **no** underline and appears only in the list ("Went back from 1:6:3 (ٱلْمُسْتَقِيمَ) to ٱهْدِنَا 1:6:1").
  - **Every word:** a hover title naming the kind. No console errors.
- **What this does not show:** this is a headless render with a synthetic tone. It is not the user's visual check, a physical phone, or real recitation. The marks come from a prepared script.

**Notes from the walkthrough (no app defect):**
- The Step 2 instructions wrongly gave وَإِيَّاكَ as the word at 1:5:2. The frozen data and the app both show نَعْبُدُ, which is correct, because 1:5 reads إِيَّاكَ نَعْبُدُ وَإِيَّاكَ نَسْتَعِينُ.
- A headless run against the user's backend on port 8000 reached 1:7:9 with no marks. That matches the default script `fatiha_in_order`, so the user's backend had probably been restarted without `RECITATION_SCRIPT=fatiha_mistake_marks`. The manual Step 3 needs the backend started with that variable.

## 9. Phase 1 closure classification (2026-12-25)

No approved decision was changed, and nothing was implemented. Each open finding is placed in exactly one group.

| Group | Findings | Why |
|---|---|---|
| **Phase 1 closure blockers** | F-16 (manual A12 checks, now including MM-2 to MM-7), F-26 (mistake-mark browser check, in progress), F-17 / F-M1 (touch-target decision: fix or accept) | Closure needs recorded manual passes and the user's decisions; see `docs/PHASE1_APPLICATION_PLAN.md` §6.10 |
| **Known limitations (accepted or mitigated)** | F-21 (marks only on confirmation), F-22 (starting mid-passage is not marked), F-23 (unclear can be a wrong word or a recognition error; wording mitigates) | Consequences of D-006 and D-027; documented in the UI wording and §6.9 |
| **Deferrable improvements** | F-19 and F-20 (restart detail names the newly confirmed word; needs an A4 aligner change and approval), F-25 (marks not saved; no jump to a marked word; saving needs a decision beyond D-038) | Not required for the Phase 1 acceptance criteria; the current behaviour is safe and documented |
| **Phase 2** | F-01, F-02, F-03, F-09 to F-15, F-24 | Real recognition, S3 integration, ML runtime, dataset and evaluation work, and threshold tuning, all behind the A9 and E0 gates |
| **Outside the current scope (needs a scope decision)** | F-07 (reference-Qari comparison), F-08 (pronunciation and Tajweed, D-007; FR-07/08 deferred by D-031) | Not part of Phase 1 or of the approved E0–E4 sequence |

Status changes in this review:
- **F-16:** Open. The pending list was refreshed in `docs/A12_MANUAL_VERIFICATION.md` §7.
- **F-26:** In progress. MM-1 passed manually; MM-2 rendered correctly headless; MM-2 to MM-7 are pending manually.
- **F-04 to F-06:** Done, awaiting review (unchanged).

