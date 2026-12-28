# User Manual

Noor-Al-Mushaf shows a Quran passage and follows your recitation, highlighting the word you have reached. This manual describes the prototype as it is on 2026-12-26.

> **Speech recognition (since 2026-12-28, `D-055`).** When the backend is started normally, the application listens to your recitation with a real Arabic speech-recognition model (a research baseline). The Live Recitation page then shows **Real speech recognition · not validated**: it follows your recitation, but its accuracy has not been measured against the 85% target yet, so a highlight can be late or, rarely, wrong.
>
> **TEST MODE** is a development mode. When the screen says **TEST MODE**, the highlighting comes from a prepared script and is not checking what you recite.
>
> **Speed on a laptop.** The model runs once for every 2.5 s of new audio and needs about 2 s of computer time for it, so the highlight follows about 3–5 s behind you. If the computer cannot keep up (for example, because another heavy program is running), the application stops the session with **"The server is not keeping up with the audio"** rather than show stale positions.

## 1. Opening the application

Open the address your administrator gave you (for a local setup, http://127.0.0.1:5173/). Nothing uses your microphone until you press **Start recitation**.

The application has six pages, listed in the sidebar (on a phone: the menu button at the top left, or the bar at the bottom):

| Page | What it is for |
|---|---|
| **Dashboard** | where you stopped (if saving is on), sessions from this visit, the Tajweed checks this version supports, shortcuts |
| **Quran Reader** | reading the text. Text size buttons, **Go to Ayah** (type for example `89:1`), and **Focus mode** (hides everything except the text; press Esc or **Exit focus** to leave) |
| **Live Recitation** | the session controls next to the text, with the current state: Ready, Connecting, Listening, Paused, Uncertain, Error or Completed |
| **Tajweed Practice** | what each supported rule checks, and the results of the current session with filters by rule and outcome |
| **Learning Progress** | saved reading positions and this visit's sessions. These figures count activity, not how well you recited |
| **Settings** | theme (System, Light or Dark), text size and contrast, saving your place, and a **Microphone check** that tests your microphone locally and sends nothing |

**Click any word** in the text to see its Surah, Ayah, word number and ID, and any mark or Tajweed result for it in the current session. **Next word** and **Previous word** move through the text.

The theme choice is kept in this browser only. The list of sessions from this visit is kept in memory only and disappears when you close or reload the page.

## 2. Choosing what to read

- **Presets:** **Al-Fatiha** (1:1–1:7) or **Juz 30** (78:1–114:6).
- **One Surah:** pick it from the Surah selector. The 38 Surahs of the prototype's scope are listed (Al-Fatiha and Surahs 78–114), each with its number of Ayahs.

The passage appears right to left in the Uthmani script, with a numbered marker after each Ayah. The text is the Tanzil Uthmani text, shown exactly as published; the application never changes it.

Choosing another passage ends any recitation in progress and clears its highlight and marks.

## 3. Reciting

| Button | What it does |
|---|---|
| **Start recitation** | asks for microphone permission the first time, then starts a session for the passage on screen. After a failure it reads **Start a new session** |
| **Pause** | stops the microphone completely (the browser's recording indicator turns off). The highlight stays where it was |
| **Resume** | turns the microphone back on and continues the same session (**Try resuming again** if the microphone could not be reopened) |
| **Stop** | ends the session and releases the microphone. The last highlight and any marks stay visible as a record |

**What the highlight means:**
- The highlighted word is the last **confirmed** position.
- When the application is unsure, it says so and **keeps the last confirmed word**. It does not guess.
- After Pause or Stop, the highlight may move one more word, because audio recorded just before the press is still being answered.

Juz 30 is long; the reader scrolls to keep the highlighted word in view.

## 4. Marked words

The tracker may mark words in the passage (`D-041`):

| Mark | Meaning |
|---|---|
| **Unclear match** (double underline) | a word was heard but did not match well |
| **Not heard** (dashed underline) | the tracker moved past a word it did not hear |
| **Went back** (dotted underline) | the recitation returned to an earlier word; the underline is on the word returned to |

The list beside the reader shows each mark with the correct word from the Quran text. These marks are about **position only**. The application does not judge pronunciation or Tajweed. In TEST MODE the marks come from the script, not from you.

## 5. When something goes wrong

| Message (shortened) | What to do |
|---|---|
| Microphone access was blocked | allow the microphone for this site in the browser's settings, then try again |
| No microphone was found / The microphone was disconnected | connect the microphone, then start again |
| The microphone could not be opened | another application may be using it; close it, then try again |
| The server is not responding | check that the server is running, then press **Try again** |
| Connection problem … retrying | wait; the application retries by itself. If it then says "The connection to the server was lost", start a new session |
| Speech recognition was briefly unavailable | nothing to do; it keeps listening |
| Speech recognition is not responding | the session was ended; start a new one later |
| No speech recognition is available on the server yet | the server has no recogniser configured; recitation can't start |
| The server is busy: all recitation sessions are in use | try again in a few minutes |

In every case the Quran text stays on screen, and the highlight stays on the last confirmed word.

## 6. Display settings and saving your place

**Display:** text size and contrast can be changed at any time. They are kept in this browser only, until you choose to save them.

**Saving your place (optional).** Nothing is sent to the server for saving until you turn it on.
- **Turning it on** creates an anonymous key in this browser. The server keeps your text size and contrast, plus, for each passage, the last confirmed word where you paused or stopped.
- **When you come back** to that passage, a note shows where you stopped. The microphone does not start by itself.
- **Pause saving** stops saving new positions and keeps what is already saved.
- **Delete saved positions** removes your saved places and keeps saving switched on.
- **Turn off and delete my data** deletes everything stored for you and the browser's key. The old key can't be used again.
- Data unused for **90 days** is deleted automatically.

**Never stored:** your voice or any audio, transcripts, or the Quran text itself. Your microphone audio is processed in memory and discarded.

## 7. Phones and small screens

The application adapts to narrow screens: the sidebar becomes a menu and a bottom bar, and on phones the long Surah list is replaced by the single-Surah selector. It has been checked in browser emulation at 375 × 812 (all six pages) and at 820 × 1180. It has not yet been checked on a physical phone.

## 8. Limitations of this prototype

- **No speech recognition yet (TEST MODE).**
- No claims about accuracy: the 85% target has not been evaluated.
- Passages: Al-Fatiha and Juz 30 only.
- Not included: recitation audio playback, memorisation tools, Tajweed feedback, comparison with a reference Qari.
- Tested in Chrome and Edge; not in Firefox or Safari.
