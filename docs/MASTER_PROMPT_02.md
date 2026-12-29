# Noor-Al-Mushaf · Reader and practice revision

Work in the existing desktop repository. Preserve the verified Quran text, local real ASR, opt-in storage and privacy boundaries. Keep the earlier implementation brief for reference.

## First milestone · Learner controls

1. Reproduce the feedback and playback failures. Ensure Feedback, Memorization, the Library and Live Recitation have reliable passage data. Display all available Surahs by name, the current ayah and its reference. Keep playback and the verse together during selection, replay and automatic advance. Handle loading, failure and retry separately from audio. Verify against the real API.
2. Keep the quick interim transcript. Put visible word boxes on the actual Arabic passage in Live Recitation. Follow the confirmed word, retain the last reliable position during uncertainty and keep the active box in view. Distinguish tentative and confirmed evidence. Reset on passage or session changes. Never substitute generated text.
3. Remove Apply from Urdu commands. A final recognized command such as اگلی آیت or next ayat should immediately update the visible player, once per utterance. Keep explicit microphone activation, reject unclear speech safely, preserve an accessible keyboard alternative and release resources on exit.

## Second milestone · Visual redesign

Create a dedicated animated entrance before the workspace. Give it an original visual identity and clear entry into reading or practice. Extend it across every tab. Prioritize readable Quran typography, clear hierarchy, fewer simultaneous controls, compact navigation and a calm responsive layout. Respect reduced motion, focus, contrast, themes and existing display preferences. Keep secondary controls accessible and preserve direct links.

## Acceptance

Build and run regression checks. Exercise the real local endpoints and playback, confirm the live word styles and command behavior, and inspect the updated pages at desktop and mobile widths. Launch the local app and leave the entrance open for review. Report remaining limits, including anything that requires the learner's microphone.
