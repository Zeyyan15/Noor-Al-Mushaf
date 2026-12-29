import type { SurahSummary } from "../api/contracts.ts";
import { readJson } from "./studyTools.ts";

const digest = "aa0bf9278a177a12e6d9bef621ce37a1d24fa35168b5ae9c13ebcbe01e3686cf";
type StudyText = { chapters: SurahSummary[]; verses: Map<string, string> };
let pending: Promise<StudyText> | undefined;

export function indexText(raw: string): StudyText {
  const verses = new Map<string, string>();
  const chapters: SurahSummary[] = [];
  for (const line of raw.split(/\r?\n/)) {
    const match = /^(\d+)\|(\d+)\|(.+)$/.exec(line);
    if (!match) continue;
    const s = +match[1], a = +match[2];
    if (s === chapters.length + 1) chapters.push({
      surah_number: s, ayah_count: 0, in_mvp_scope: s === 1 || s >= 78,
    });
    const chapter = chapters[s - 1];
    if (!chapter || a !== chapter.ayah_count + 1) throw Error("Invalid verse order");
    chapter.ayah_count++;
    verses.set(s + ":" + a, match[3]);
  }
  if (chapters.length !== 114 || verses.size !== 6236) throw Error("Incomplete Quran text");
  return { chapters, verses };
}

async function bundled() {
  const response = await fetch("/tanzil-aa0bf927.txt", {signal: AbortSignal.timeout(4500)});
  if (!response.ok) throw Error("Local copy unavailable");
  const bytes = await response.arrayBuffer();
  const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  if (Array.from(hash, n => n.toString(16).padStart(2, "0")).join("") !== digest)
    throw Error("Invalid text digest");
  return indexText(new TextDecoder().decode(bytes));
}

export function studyText() {
  return pending ??= bundled().catch(error => { pending = undefined; throw error; });
}

export async function chaptersForPractice(signal: AbortSignal): Promise<SurahSummary[]> {
  try {
    return (await studyText()).chapters;
  } catch {
    const {surahs} = await readJson("/api/v1/surahs", signal);
    if (surahs?.length !== 114) throw Error("Missing Surahs");
    return surahs;
  }
}

export async function verseForPractice(id: string, signal: AbortSignal): Promise<string> {
  try {
    const text = (await studyText()).verses.get(id);
    if (text) return text;
  } catch { /* API fallback for installations without the bundled file. */ }
  const {ayahs} = await readJson("/api/v1/passages/" + id + "-" + id, signal);
  if (ayahs?.[0]?.ayah_id !== id || !ayahs[0].display_text) throw Error("Missing ayah");
  return ayahs[0].display_text;
}
