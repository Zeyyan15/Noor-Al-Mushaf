# A10 failure-test set: error handling and recovery

Implementation Phase 1, milestone A10. Written 2026-12-25.

This is the documented failure-test set that the A10 acceptance criterion asks for (`docs/PHASE1_APPLICATION_PLAN.md` §6, A10 row). Each failure has an ID, the expected behaviour, and the automated test that checks it. The manual procedure at the end is for a person to run in a browser with the scripted provider. **None of the manual checks has been performed yet.**

All automated tests use synthetic audio and test doubles. No microphone, recognition model, download or network service is involved. A9 is blocked, so the only provider is the development/test-only scripted provider, shown as TEST MODE. These tests show that failures are handled safely. They say nothing about recognition accuracy or latency.

## 1. Rules every failure must follow

1. **No false progress.** Only an HTTP 200 answer with `POSITION_AVAILABLE` moves the highlight. A rejected, failed, lost or late answer never does.
2. **The last highlight is kept.** It stays on screen as "held" while the session can continue, and as "ended" once it can't.
3. **Short, fixed messages.** No stack traces, exception text or raw server text reach the user. The backend returns the A1 `ErrorBody` and logs only exception type names.
4. **Connection problems are named as connection problems** ("Connection problem … not speech recognition"). Provider problems are named as recognition problems.
5. **Retries are bounded.** A request with no answer is retried at most twice (after 250 ms and 1 s). Creating a session is never retried automatically.
6. **No endless sending.** 3 provider failures in a row, 10 rejected chunks in a row, or 20 unanswered chunks end the session.
7. **No silent replacement.** If a session is gone, the user is told to start a new one. A new session starts with no highlight, status or counts, and an old session's late answers can't reach it.
8. **The microphone is released** whenever a session ends or fails, and is never reopened without the user pressing a button.
9. **No audio is stored, logged or replayed.** Audio stays in memory only until its request completes.

## 2. Backend failures (`backend/tests/test_error_handling.py`, unless noted)

| ID | Failure | Expected | Test |
|---|---|---|---|
| B-01 | Unknown session ID | 404 `SESSION_NOT_FOUND`, A1 body | `test_failure_catalogue_is_safe_and_recoverable[B-01…]` |
| B-02 | Malformed session ID | 404 `SESSION_NOT_FOUND` | `…[B-02…]` |
| B-03 | Unsupported audio format | 415 `UNSUPPORTED_AUDIO_FORMAT`, chunk not consumed | `…[B-03…]` |
| B-04 | Malformed header | 400 `INVALID_HEADER`, not consumed | `…[B-04…]` |
| B-05 | Odd byte length (malformed audio) | 400 `MALFORMED_AUDIO`, consumed, highlight kept | `…[B-05…]` |
| B-06 | Empty body | 422 `EMPTY_AUDIO`, highlight kept | `…[B-06…]` |
| B-07 | Unusable audio | 422 `UNUSABLE_AUDIO`, highlight kept | `…[B-07…]` |
| B-08 | Provider unavailable | 503 `PROVIDER_UNAVAILABLE`, highlight kept | `…[B-08…]` |
| B-09 | Provider raises an exception | 500 `RECOGNITION_FAILED`, exception text not exposed | `…[B-09…]` |
| B-10 | Provider returns an error result | 500 `RECOGNITION_FAILED` | `…[B-10…]` |
| B-11 | Duplicate chunk | 409 `DUPLICATE_SEQUENCE` | `…[B-11…]` |
| B-12 | Sequence gap | 409 `SEQUENCE_GAP` | `…[B-12…]` |
| B-13 | Oversized chunk | 413 `PAYLOAD_TOO_LARGE` | `…[B-13…]` |
| B-14 | Provider timeout | 503 `PROVIDER_TIMEOUT`, next chunk processed on a fresh stream | `test_provider_timeout_is_503_safe_and_recoverable` |
| B-15 | Unforeseen failure in the chunk pipeline (`D-034`) | 500 `INTERNAL_ERROR` with no `recitation`, session closed, stream released | `test_unexpected_failure_is_500_internal_error_and_releases_everything` |
| B-16 | Unforeseen failure in any route | 500 `INTERNAL_ERROR`, A1 body, no exception text | `test_unexpected_failure_anywhere_in_a_route_is_a_safe_500` |
| B-17 | Pause or resume on an expired session | 409 `SESSION_NOT_ACTIVE` (End on an ended session stays an idempotent 200) | `test_lifecycle_actions_on_expired_session_are_explicit` |
| B-18 | Session forgotten after retention, or the backend restarted | 404 `SESSION_NOT_FOUND` | `test_forgotten_session_is_404_session_not_found` |
| B-19 | Abandoned session (closed tab, lost network, no End call) | Released by the new background sweep, every 30 s, with no request needed | `test_background_sweep_releases_an_abandoned_session_without_any_request`, `…_leaves_active_sessions_alone` |
| B-20 | The sweep itself fails | Logged by type name only; the loop keeps running | `test_background_sweep_survives_a_failing_sweep` |
| B-21 | Server start and stop | Sweep task started in the lifespan, cancelled cleanly at shutdown | `test_app_lifespan_starts_and_stops_the_sweeper` |
| B-22 | Capacity exhausted (`D-035`) | 503 `PROVIDER_UNAVAILABLE`, `details.reason = SESSION_CAPACITY` | `test_recitation_api.py::test_concurrent_session_limit` |
| B-24 | Unknown route, API or non-API (`D-037`) | 404 `ROUTE_NOT_FOUND`, A1 body with `error_code` and `message` only | `test_unknown_route_is_404_route_not_found` |
| B-25 | Unsupported method on an existing route (`D-037`) | 405 `METHOD_NOT_ALLOWED` with the standard `Allow` header | `test_unsupported_method_is_405_with_allow_header`; unchanged `SESSION_NOT_FOUND`/`PASSAGE_NOT_FOUND`: `test_unknown_session_keeps_session_not_found`, `test_unknown_passage_keeps_passage_not_found` |
| B-23 | No audio in logs, responses, disk or network | — | `test_recitation_api.py::test_audio_never_reaches_logs_or_responses`, `…no_disk_or_network…`; `test_recitation_privacy.py` |

For B-01 to B-13, the catalogue test also checks:
- the response validates as the A1 `ErrorBody`;
- nothing that looks like a stack trace, a source path or the exception text appears;
- no `position` or `status` field is present;
- any `recitation` context carries the *unchanged* last confirmed position;
- the session is still `ACTIVE` and processes the next expected chunk (recovery).

## 3. Frontend failures (`frontend/src/recitation/errorRecovery.test.ts`, unless noted)

| ID | Failure | Expected | Test |
|---|---|---|---|
| F-01 | Temporary network interruption | "Reconnecting" shown while retrying, then cleared; the chunk is confirmed only by the server's answer | F-01 |
| F-02 | Proxy or gateway error page while the backend restarts | Treated as a connection problem and retried; recovers | F-02; `recitationClient.test.ts` |
| F-03 | Connection lost for good | At most 3 attempts; "connection … lost" message; microphone released; nothing falsely confirmed | F-03 |
| F-04 | Backend down when starting | "Could not be reached … check that the server is running"; no session; microphone never opened; not retried | F-04 |
| F-05 | Backend restarted (404 `SESSION_NOT_FOUND`) | Its own message; last highlight kept as "ended"; no End call | F-05 |
| F-06 | Session expired (409 `SESSION_NOT_ACTIVE`) | A different message from F-05 | F-06 |
| F-07 | One provider timeout | Short explanation, highlight kept, still listening | F-07 |
| F-08 | Provider keeps failing | Session ends after 3 in a row; recognition message, not a connection one; microphone released; End sent; no more audio sent | F-08 |
| F-09 | Provider failures separated by successes | The counter resets; the session continues | F-09 |
| F-10 | Many unusable chunks in a row | Session ends with a "check the microphone" message | F-10 |
| F-11 | Unexpected server error (`INTERNAL_ERROR`) at start, chunk or control | Fixed messages; server text never shown | F-11 |
| F-12 | Pause can't reach the server | Bounded retries; session stops; microphone released | F-12 |
| F-13 | Resume refused because the session expired while paused | Message shown; microphone released; not reopened on its own | F-13 |
| F-14 | Stop can't reach the server | Notice that the server will expire the session; microphone released | F-14 |
| F-15 | Microphone permission denied | Session ended; no second permission request by itself | F-15 |
| F-16 | Microphone disconnected | Captured audio sent, microphone released, session ended | F-16 |
| F-17 | Start pressed twice | One session only | F-17 |
| F-18 | Start a new session after a failure | Fresh session: no old highlight, failure, rejection, update or counts | F-18 |
| F-19 | An old session's late answer | Can't reach the new session | F-19 |
| F-20 | A rejection right after a confirmation | Highlight not advanced; shown as "held" | F-20 |
| F-21 | Passage load fails because the backend is down | "The server is not responding … Try again"; no Quran text shown | `QuranReader.test.tsx` (load errors) |
| F-22 | Panel during a retry | Shows the connection-problem line; replaced by the failure message if retrying fails | `RecitationPanel.test.tsx` (A10 test) |

Already covered by earlier milestones and still passing:
- duplicate, late and out-of-order answers (`confirmedPosition.test.ts`, A8);
- a lost response confirmed by the server's duplicate answer;
- backlog limit and resume refused by the microphone (`recitationController.test.ts`);
- passage change retiring the old session (`surahSelection.test.tsx`).

## 4. Acceptance criterion (plan §6, A10)

- **"≥ 95% of the defined invalid-input and recoverable-failure tests handled without a crash":** all automated tests for B-01 to B-23 and F-01 to F-22 pass (see §6). That is 100% on synthetic inputs.
- **"≥ 9 of 10 simulated recoverable failures show a clear message and allow retry":** the simulated recoverable failures are F-01, F-02, F-04, F-05, F-06, F-07, F-08, F-12, F-13, F-15 and F-16 (11 in all).
  - F-01, F-02 and F-07 recover by themselves and keep the session.
  - The other 8 show a fixed message, and the panel offers "Start a new session" (Try again for passage loading).
  - So 11 of 11 pass in the automated tests. **This is not yet confirmed in a real browser** (see §5).

## 5. Manual failure procedure (scripted provider, TEST MODE)

**Status: NOT PERFORMED.** Record each result as pass or fail when it is run.

**Set-up.** Use two PowerShell windows.
- Backend window, from the project folder:
  ```powershell
  $env:RECITATION_PROVIDER = "scripted"
  .\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
  ```
- Frontend window: `cd frontend; npm run dev`, then open http://127.0.0.1:5173/ and choose **Al-Fatiha**.

The scripted provider follows a prepared script, not your voice. Speak or hum so the chunks count as voiced.

| ID | Steps | Expected |
|---|---|---|
| M-01 Backend stopped during a session | Start recitation, wait for a highlight, then press Ctrl+C in the backend window | Within a few seconds: "Connection problem … retrying" briefly, then "The connection to the server was lost…". The highlight stays, drawn as ended. The browser's microphone indicator turns off. The Quran text stays. |
| M-02 Backend restarted | After M-01, restart the backend with the same two commands, then press **Start a new session** | A new session starts with no old highlight. The highlight moves again from the script's start. |
| M-03 Provider unavailable | Stop the backend. Start it with `$env:RECITATION_SCRIPT = "drill_provider_unavailable"` also set, then Start recitation | After the first Ayah, one "briefly unavailable" note while recitation continues. After the second Ayah, three failures in a row end the session with "Speech recognition is not responding…". Microphone released. The highlight is kept. |
| M-04 Provider timeout | As M-03, with `$env:RECITATION_SCRIPT = "drill_provider_timeout"` | After the first two Ayahs, one chunk takes about 2.5 s and is reported as "took too long". The highlight is kept and the session continues. The script then starts again from its beginning (a timed-out stream is replaced, A7), so this repeats every 11 voiced chunks. Press Stop afterwards. |
| M-05 Microphone permission denied | Block the microphone for 127.0.0.1 in the browser's site settings, then Start recitation | Microphone-permission message; the session is ended; there's no automatic second prompt. Allow the microphone again, then **Start a new session** works. |
| M-06 Passage load with the backend down | Stop the backend, then pick another passage | "The server is not responding. Check that it is running, then select Try again." No Arabic text shown. Restart the backend, then **Try again** loads it. |

Afterwards, clear the variables (`Remove-Item Env:RECITATION_SCRIPT`), or close the window.

## 6. Results (2026-12-25)

| Check | Result |
|---|---|
| Python tests, full suite | 810 passed, 0 failed (1 third-party Starlette deprecation warning, as before) |
| of which new in A10 | 25 in `test_error_handling.py`, 2 drill tests in `test_scripted_e2e.py`, and 2 more shipped-script cases in `test_scripted_provider.py` |
| Frontend tests | 255 passed, 0 failed (21 new) |
| TypeScript check, production build | passed |
| Ruff, Black | passed |

## 7. Known limitations

- ~~Unknown routes and wrong HTTP methods return FastAPI's default body.~~ **Resolved 2026-12-25 by `D-037`** (B-24, B-25).
- **The background sweep runs every 30 s,** so an abandoned session lives for up to its inactivity limit (600 s) plus 30 s.
- **After a provider timeout, the scripted provider's script starts again** (A7 behaviour). A real provider may behave differently.
- **Failure limits are fixed starting values,** not tuned: 3 provider failures, 10 rejections, 2 retries, a backlog of 20.
- **Recovery never resumes the old session** after the backend restarts; the user starts a new one. This is intentional.
- **The manual procedure (§5) has not been run.**
