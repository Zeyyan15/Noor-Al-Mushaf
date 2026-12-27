# S7: Audio Storage and Privacy Plan

Implementation Phase 2 foundation task S7 (`docs/PHASE2_READINESS_REVIEW.md` §2). Written 2026-12-25; **awaiting review**. Documentation only.

> **Status of this plan.**
> - **Nothing here authorises anything.** No audio was downloaded, recorded, opened or processed while writing it. No model was run or trained, and no file was deleted or moved.
> - It does not change any dataset's licence status. Muaalem and AQQD stay **not approved** (`D-025`, `D-029`), and S6 adoption does not authorise evaluation.
> - Items marked **BINDING** restate rules that are already approved; this plan does not change them. Items marked **PROPOSED** are defaults for the user to approve. Items marked **OPEN** have no answer yet.
> - The only file listing behind this plan is the size and name of the locally retained shards (§2.2). They were listed, not opened.

## 1. Kinds of audio and derived data

| Kind | What it is | Exists today? | Governing rules |
|---|---|---|---|
| **A. Live app audio** | microphone audio a user sends while reciting in the application | only transiently, while a session runs | **BINDING** (§3): in memory only; never stored |
| **B. Third-party dataset audio** | recordings from published datasets (Muaalem, AQQD or any later candidate) used for evaluation or training | yes: a retained Muaalem subset (§2.2) | permission-gated (`D-025`, `D-029`); §4 |
| **C. User-recorded (participant) audio** | recordings made on purpose for the project, e.g. the future user-condition evaluation (design §5.8.2) | **no**; no recording is planned or approved | consent-gated; §5 |
| **D. Derived data** | features, frame posteriors, logits, free-decoding transcripts, model checkpoints, per-chunk tracker outputs | none from real audio | inherit the rights of their source audio; §6 |
| **E. Reference annotations** | manual word timings for the S6 headline (S6 §2.1, Q8) | **no** | inherit the rights of the annotated audio; personal data if the audio is kind C |

The kinds stay separate. Moving audio from one kind to another (for example, keeping live app audio as kind C) needs its own explicit consent and decision. It never happens as a side effect.

## 2. Current state (2026-12-25)

### 2.1 Live app audio

The Implementation Phase 1 application already follows the binding rules in §3, and automated privacy tests guard them (A5, A6, A10, A11; `docs/PHASE1_APPLICATION_PLAN.md`). No change is proposed.

### 2.2 Dataset audio already on this machine

During the technical verification (2026-12-13 to 2026-12-16; `docs/DATASETS.md`, `docs/MUALEM_SCHEMA_ANALYSIS.md` §11), every Muaalem shard was downloaded, checked, analysed and deleted, **except** a retained subset kept in `data/raw/muaalem/muaalem-annotated-v3/` (gitignored):

| Item | Size |
|---|---|
| The last shard of 11 Mushafs, holding Juz 30: 0.0, 1.0, 2.1, 5.0, 6.0, 7.0, 8.0, 11.0, 19.0, 24.0, 25.0 | 11 Parquet files with embedded audio, 3.65 GB in total |
| The two metadata tables (Mushaf, reciter) | < 1 MB |
| Hugging Face download cache folder (`.cache`) | 71 MB |

Points to note:
- The subset includes **all four test reciters** (Mushafs 1.0, 5.0, 8.0 and 24.0) and 7 train Mushafs (0.0, 2.1, 6.0, 7.0, 11.0, 19.0, 25.0). It holds **no validation reciter** (4, 12, 27).
- Holding these files is **not** permission to use them. They were kept from a verification done for technical evaluation only, under `NOT APPROVED` status. They must not be used for evaluation, training or annotation until the permission they need is recorded (§4).
- Whether to keep or delete them is **OPEN** (§9 Q1).
- **Correction (2026-12-25).** `docs/PHASE2_READINESS_REVIEW.md` §1 said the shards "were deleted after verification". That was incomplete: this retained subset was kept, as `docs/PROJECT_STATE.md` and the schema analysis record. The review has been corrected.

### 2.3 Storage capacity

- **C: free space** is about **8.9 GB** (measured 2026-12-25).
- **Full Muaalem** is about 97.3 GB, which doesn't fit.
- **Rough size estimates** (proportional to hours, assuming the verified 97.34 GB covers about 841 h; unverified):
  - validation split (90.03 h): about **10.4 GB**;
  - test split (115.10 h): about **13.3 GB**.
  Neither fits in the current free space alongside the retained subset.
- **Consequence.** Any permitted evaluation needs one of these, decided under `D-032` (§9 Q6):
  - an external or additional drive;
  - shard-by-shard processing (download, use, delete), as in the verification;
  - a cloud environment.

## 3. Live app audio (BINDING; unchanged)

These rules come from the SRS privacy requirement and `docs/PHASE1_APPLICATION_PLAN.md`, and are implemented in A5, A6, A10 and A11:

1. **Explicit start.** The microphone opens only after the user presses Start and grants browser permission. Pause releases it, and Resume needs another explicit action (A5).
2. **In memory only.** Audio exists only inside the request that processes it. Sessions keep counters and the tracker's text-level state, never audio bytes (A6).
3. **Never stored.** Audio is never written to disk, the database or logs.
4. **Never sent to a third party.** Browser speech recognition that sends audio to a third party is not used.
5. **Discarded** when the session ends, fails or expires. `close_stream` must discard audio.
6. **Logs and errors carry no audio.** Audio bytes and posteriors are excluded from `repr`, and error messages never contain audio.
7. **A11 stores no audio, transcripts or recognition output** (`D-038`).

**Any** future feature that would keep live audio (for example "donate this recitation") is outside these rules. It would need a new decision, separate explicit opt-in consent (§5), and a retention policy (§7). No such feature is proposed.

## 4. Dataset audio (kind B)

### 4.1 Permission gate (BINDING)

- No download, re-download, evaluation, training or annotation without the permission recorded in `docs/DATASETS.md`, with the four permissions kept separate (`D-029`):
  - **P-R**: research, including evaluation;
  - **P-T**: training and fine-tuning;
  - **P-D**: redistribution;
  - **P-C**: commercial use.
- The licence and the **rights in the recordings** are both needed. An open licence tag is not evidence of recording rights (`D-025`).
- The user approves each download separately.

### 4.2 Where it is stored (PROPOSED)

| Rule | Proposal |
|---|---|
| Location | a single gitignored folder per dataset and revision, under `data/raw/<dataset>/<revision>/`, as now |
| Version control | **never committed.** `data/raw/` is already gitignored. Extending `.gitignore` to other audio and array formats (`*.flac`, `*.ogg`, `*.parquet` outside `data/`, `*.npy`, `*.npz`) is proposed but **not done** (documentation-only task) |
| Cloud sync | dataset audio must not sit in a folder synced to a cloud service unless the licence allows that transfer. **Whether the project folder (under the Desktop) is cloud-synced is unverified** (§9 Q4) |
| Reports | `reports/` never contains audio or audio arrays, only metrics, clip IDs and timings |
| Manifest link | every stored file is listed (path, SHA-256, dataset revision) so it can be found and deleted later |

### 4.3 Processing modes

- **Shard-by-shard (preferred while disk is short):**
  - download one shard;
  - verify its hash;
  - process it;
  - write only derived outputs that the permission allows;
  - delete the shard;
  - record the deletion (§7.3).
- **Stored subset:** only when the permission allows keeping a copy, with its retention recorded (§7.1).
- **In memory:** a shard's audio is decoded in memory. Decoded audio is never written back to disk as WAV or arrays, unless a later approved step needs cached features (§6).

### 4.4 Cloud processing

Sending dataset audio to a cloud GPU (for example Google Colab, considered in the hardware review) is a **transfer to a third party's infrastructure**.
- It needs the dataset's permission to cover that use.
- Notebooks must not print, play or plot audio in shared outputs.
- Cloud copies must be deleted at the end of each session, with the deletion recorded.
- Whether cloud processing is used at all waits for `D-032` (§9 Q6).

## 5. Participant audio and consent (kind C)

**None exists, and no recording is approved.** If the user-condition evaluation (design §5.8.2) is ever approved, these rules apply. They are PROPOSED unless marked BINDING.

1. **Ethics first (BINDING by the design doc §5.8.2).** Institutional ethics approval before any recording.
2. **Explicit, separate opt-in.**
   - Recording for the project is a separate consent from using the app and from saving progress (`D-038`).
   - Nothing is pre-ticked. Each purpose has its own choice:
     - evaluation (P-R);
     - training (P-T);
     - redistribution (P-D);
     - commercial use (P-C).
   - A participant may agree to evaluation only.
3. **Informed.** The consent text states:
   - what is recorded;
   - where it is stored (including any cloud processing);
   - who can access it;
   - how long it is kept;
   - how to withdraw;
   - that a model already trained on the audio cannot fully "unlearn" it (§7.2).
4. **Minors.** Guardian consent and the child's own assent. Children are recorded only if ethics approval covers them.
5. **Minimal metadata.** Pseudonymous speaker ID, self-reported gender and age band, and device type. No names, contact details, IP addresses or device fingerprints with the audio. Consent forms (which identify people) are stored **separately** from the audio, linked only by the pseudonymous ID.
6. **Recording in the app** (if ever used for this) uses a separate, clearly labelled mode with its own start button and a visible recording indicator. It never piggybacks on normal recitation sessions.
7. **Rights entry.** Recorded in `docs/DATASETS.md` before the audio is used.

## 6. Derived data (kind D) and annotations (kind E)

- **Same rights as the source.** Features, posteriors, logits, transcripts, checkpoints and annotations carry the permissions of the audio they came from. A checkpoint trained on audio without P-T must not exist; one without P-D must not be shared.
- **Posteriors and features** are treated as audio-derived. They are not logged (§8), and they are cached on disk only when an approved step needs it, under the same retention and deletion rules as their source.
- **Per-chunk tracker outputs** (status, position, timings, clip IDs) may be kept in evaluation reports. They contain no audio.
- **Free-decoding transcripts** of participant audio are personal data. They are stored only if the consent covers it, and never in logs.
- **Annotations of participant audio** are stored with the audio's protections, under pseudonymous IDs.

## 7. Retention and deletion

### 7.1 Retention

| Kind | Retention |
|---|---|
| A. Live app audio | none: discarded at the end of each request and session (**BINDING**) |
| B. Dataset audio | only while its recorded permission is valid **and** a current approved task needs it. Deleted when the task ends, the permission is withdrawn or lapses, or the project ends. Each stored subset's retention is recorded in `docs/DATASETS.md` (PROPOSED) |
| B. Retained Muaalem subset (§2.2) | **OPEN** (§9 Q1): keep pending licensing, or delete now and re-download only if permitted |
| C. Participant audio | a fixed period stated in the consent form. **The period is OPEN** and must be set before any recording (§9 Q2) |
| D, E. Derived data and annotations | no longer than the source's retention, unless the permission explicitly allows longer (e.g. a published model under P-D) |
| Evaluation reports (no audio) | kept for the project record |

### 7.2 Withdrawal (kind C)

- On withdrawal, the participant's audio, annotations and stored transcripts are deleted. **The time limit is OPEN** (§9 Q3).
- Checkpoints already trained on that audio cannot have its influence removed. The consent text must say so. Whether such checkpoints are kept, retrained or deleted is **OPEN** (§9 Q3).

### 7.3 Deletion procedure (PROPOSED)

1. List the files from the storage manifest (§4.2), by path and SHA-256.
2. Delete them, **including** cache folders (e.g. the Hugging Face `.cache`), temporary folders, cloud copies and any backup.
3. Verify that none of the listed paths exists and that no file with a listed hash remains in the project folder.
4. Record the deletion in a log: date, dataset and revision, file count, total size, reason, and who did it. The log holds **no audio and no participant identity**.

On a solid-state drive, ordinary deletion doesn't guarantee the data is unrecoverable. Protection at rest therefore relies on disk encryption (§8.1), whose status is unverified (§9 Q5).

## 8. Access control, encryption, logging and failure cleanup

### 8.1 Access control and encryption (PROPOSED)

- **Local machine.** Audio is kept only on the development laptop's own user account. **Whether full-disk encryption (e.g. BitLocker) is on is unverified** (§9 Q5). For participant audio, encryption at rest is required before any recording.
- **Participant audio:**
  - stored in an encrypted container;
  - access limited to named project members, recorded in a short access list;
  - never on shared or public drives.
- **Version control.** No audio, audio arrays, consent forms or participant metadata are ever committed.
- **Transport.** The application uses HTTPS in deployment (SRS security requirement). Local development uses `127.0.0.1` only. PostgreSQL stays bound to localhost (A11).
- **Experiment tracking** (`D-009`, MLflow vs W&B, pending). A hosted tracker is a third party, so no audio, posteriors or participant transcripts are uploaded to it, and audio media panels are not used.

### 8.2 Logging restrictions

- **BINDING (Phase 1):** no audio in logs, responses, error messages or the database.
- **PROPOSED (Phase 2 tools):** Phase 2 scripts may log clip IDs (`segment_uid`), passage IDs, metrics, timings, configuration hashes and counts. They must never log:
  - audio samples or file contents;
  - feature or posterior arrays;
  - participant transcripts;
  - consent data;
  - bearer tokens (`D-038`).
- Exceptions and tracebacks must not include audio arrays. Contract objects already exclude audio from `repr`.
- Crash dumps and debugger snapshots are not kept for runs that hold participant audio.

### 8.3 Temporary files and failure cleanup (PROPOSED)

1. **One temp folder per run**, inside a gitignored path (e.g. `data/interim/<run-id>/`). Never the shared OS temp folder for participant audio.
2. **Delete on every exit path.** The run's temp folder is removed in a `finally` block on success, error and interruption.
3. **Sweep at start.** Each run first deletes stale temp folders left by crashed runs, and reports what it removed (names and sizes only).
4. **Space check before download.** Free space is checked against the expected size, with a margin, before any download starts. A download that would not fit is not started.
5. **Partial downloads** are written under a temporary name and deleted if the download fails or the hash doesn't match.
6. **Out of memory or disk full** stops the run and triggers the same cleanup. A run that failed to clean up is reported as such and listed for a manual check.
7. **Tests** use synthetic audio only and pytest's temporary folders, which are removed afterwards.

## 9. Open questions (no answer proposed)

| # | Question | Why it is open |
|---|---|---|
| Q1 | **Keep or delete the retained Muaalem subset** (11 shards, 3.65 GB, including all four test reciters; §2.2) while licensing is unresolved | Keeping it avoids a re-download if permission is granted; deleting it removes unlicensed audio from the machine. A user decision |
| Q2 | Retention period for participant audio (kind C) | Must be stated in the consent form before any recording |
| Q3 | Withdrawal time limit, and what happens to checkpoints already trained on withdrawn audio | Needs the user's and ethics board's decision |
| Q4 | Is the project folder (under the Desktop) synced to a cloud service? | Not checked. If it is, the retained audio may already be copied to that service |
| Q5 | Is full-disk encryption on for this laptop? | Not checked |
| Q6 | Where permitted evaluation or training audio will be stored and processed: external drive, shard-by-shard, or cloud | Validation (~10.4 GB) and test (~13.3 GB) don't fit in the current 8.9 GB free; depends on `D-032` |
| Q7 | Whether `.gitignore` is extended to other audio and array formats | Proposed in §4.2; not done because S7 is documentation only |
| Q8 | Whether any participant recording will happen within the FYP at all | Needs ethics approval, recruitment and the user's decision |

## 10. Proposed defaults awaiting approval

| ID | Proposal |
|---|---|
| D-S7-1 | Adopt this plan as the storage and privacy plan for Phase 2 audio; the binding Phase 1 rules stay unchanged |
| D-S7-2 | Dataset audio: one gitignored folder per dataset and revision; a storage manifest (path, SHA-256, revision); never in `reports/` or version control (§4.2) |
| D-S7-3 | Shard-by-shard processing as the default while disk space is short (§4.3) |
| D-S7-4 | Derived data inherits the source audio's permissions, retention and deletion (§6) |
| D-S7-5 | The deletion procedure and deletion log (§7.3) |
| D-S7-6 | The Phase 2 logging restrictions (§8.2) |
| D-S7-7 | The temp-file and failure-cleanup rules (§8.3) |
| D-S7-8 | Participant audio, if ever approved: ethics first, separate unticked consents per purpose, pseudonymous IDs, consent forms stored apart, encryption at rest, a named access list (§5, §8.1) |
| D-S7-9 | No upload of audio, posteriors or participant transcripts to any hosted experiment tracker (§8.1) |

If approved, these would be recorded as a new decision. The next free number is **D-042** (D-041 was used on 2026-12-25 for the tracking-event contract change); D-032 stays reserved for hardware.
