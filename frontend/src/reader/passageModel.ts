// Passage view model (Implementation Phase 1, A3). Pure functions, no React.
//
// Canonical-text rules:
// - Arabic text is never created, normalised or rebuilt here. Each Ayah is shown
//   as the API's verbatim `display_text`, cut into word and between-word
//   segments using the API's `start_offset`/`end_offset`. Concatenating the
//   segments gives back exactly the Ayah's `display_text`.
// - `word_id` and `passage_word_index` are copied from the API; none is generated.
// - If the response is internally inconsistent, the view model refuses to build
//   (`PassageIntegrityError`) rather than display possibly wrong text.

import type {
  PassageAyah,
  PassageId,
  PassagePosition,
  PassageResponse,
  PassageWord,
  SurahSummary,
  WordId,
} from "../api/contracts.ts";

/** MVP passage scope (D-003): Al-Fatiha and Juz 30 (Surahs 78-114). */
export const AL_FATIHA_SURAH = 1;
export const JUZ_30_FIRST_SURAH = 78;
export const JUZ_30_LAST_SURAH = 114;

export type PresetKey = "al-fatiha" | "juz-30" | `surah-${number}` | `ayah-${number}-${number}`;

export interface PassagePreset {
  key: PresetKey;
  label: string;
  description: string;
  passageId: PassageId;
  surahNumbers: number[];
  ayahCount: number;
  /** Live recitation supports this passage (D-003); every Surah can be read (D-056). */
  recitable?: boolean;
  /** D-056: names from the server's checked metadata; never invented here. */
  nameArabic?: string | null;
  nameEnglish?: string | null;
}

/** "Surah 112 · Al-Ikhlaas" when the server sent a name, otherwise "Surah 112". */
export function surahLabel(s: SurahSummary): string {
  return s.name_transliterated ? `Surah ${s.surah_number} · ${s.name_transliterated}` : `Surah ${s.surah_number}`;
}

/**
 * Builds the two MVP passage choices from the API's Surah list. End Ayahs come
 * from the API's verified Ayah counts, not from constants. A preset is omitted
 * if any of its Surahs is missing from the list or not flagged in scope.
 */
export function buildPassagePresets(surahs: readonly SurahSummary[]): PassagePreset[] {
  const bySurah = new Map(surahs.map((s) => [s.surah_number, s]));
  const presets: PassagePreset[] = [];

  const fatiha = bySurah.get(AL_FATIHA_SURAH);
  if (fatiha?.in_mvp_scope) {
    presets.push({
      key: "al-fatiha",
      label: "Al-Fatiha",
      description: `Surah ${AL_FATIHA_SURAH}`,
      passageId: `${AL_FATIHA_SURAH}:1-${AL_FATIHA_SURAH}:${fatiha.ayah_count}`,
      surahNumbers: [AL_FATIHA_SURAH],
      ayahCount: fatiha.ayah_count,
      recitable: true,
    });
  }

  const juzSurahs: SurahSummary[] = [];
  for (let n = JUZ_30_FIRST_SURAH; n <= JUZ_30_LAST_SURAH; n += 1) {
    const surah = bySurah.get(n);
    if (!surah?.in_mvp_scope) {
      return presets;
    }
    juzSurahs.push(surah);
  }
  const last = juzSurahs[juzSurahs.length - 1];
  presets.push({
    key: "juz-30",
    label: "Juz 30",
    description: `Surahs ${JUZ_30_FIRST_SURAH}–${JUZ_30_LAST_SURAH}`,
    passageId: `${JUZ_30_FIRST_SURAH}:1-${JUZ_30_LAST_SURAH}:${last.ayah_count}`,
    surahNumbers: juzSurahs.map((s) => s.surah_number),
    ayahCount: juzSurahs.reduce((sum, s) => sum + s.ayah_count, 0),
    recitable: true,
  });
  return presets;
}

/**
 * One whole-Surah choice per Surah the API flags as in MVP scope (Al-Fatiha and
 * Surahs 78-114), in Surah order. The range is Ayah 1 to the API's verified
 * Ayah count; nothing is hard-coded. No Surah names: they need an approved source.
 */
export function buildSurahPresets(surahs: readonly SurahSummary[]): PassagePreset[] {
  // D-056: every Surah the API lists can be read; `recitable` marks live-recitation scope.
  return [...surahs]
    .filter((s) => Number.isInteger(s.ayah_count) && s.ayah_count > 0)
    .sort((a, b) => a.surah_number - b.surah_number)
    .map((s) => ({
      key: `surah-${s.surah_number}` as const,
      label: surahLabel(s),
      description: `Ayahs 1–${s.ayah_count}`,
      passageId: `${s.surah_number}:1-${s.surah_number}:${s.ayah_count}`,
      surahNumbers: [s.surah_number],
      ayahCount: s.ayah_count,
      recitable: s.in_mvp_scope,
      nameArabic: s.name_arabic ?? null,
      nameEnglish: s.name_english ?? null,
    }));
}

export type Segment =
  | { kind: "text"; text: string }
  | { kind: "word"; text: string; wordId: WordId; position: PassagePosition };

export interface AyahView {
  ayah: PassageAyah;
  segments: Segment[];
}

export interface SurahGroupView {
  surahNumber: number;
  ayahs: AyahView[];
}

export interface PassageView {
  passageId: PassageId;
  totalWords: number;
  totalAyahs: number;
  groups: SurahGroupView[];
}

export class PassageIntegrityError extends Error {
  readonly problems: string[];

  constructor(problems: string[]) {
    super(`Passage data failed ${problems.length} integrity check(s).`);
    this.name = "PassageIntegrityError";
    this.problems = problems;
  }
}

/** Returns every inconsistency found in a passage response (empty when consistent). */
export function validatePassage(passage: PassageResponse): string[] {
  const problems: string[] = [];
  if (passage.words.length !== passage.total_words) {
    problems.push(`total_words ${passage.total_words} != ${passage.words.length} words`);
  }
  if (passage.ayahs.length !== passage.total_ayahs) {
    problems.push(`total_ayahs ${passage.total_ayahs} != ${passage.ayahs.length} ayahs`);
  }
  passage.words.forEach((word, index) => {
    if (word.passage_word_index !== index) {
      problems.push(`word ${index} has passage_word_index ${word.passage_word_index}`);
    }
  });
  let expectedFirst = 0;
  for (const ayah of passage.ayahs) {
    if (ayah.first_position !== expectedFirst || ayah.last_position < ayah.first_position) {
      problems.push(`Ayah ${ayah.ayah_id} positions do not continue the passage`);
    }
    let cursor = 0;
    for (let p = ayah.first_position; p <= ayah.last_position; p += 1) {
      const word = passage.words[p];
      if (!word || word.surah_number !== ayah.surah_number || word.ayah_number !== ayah.ayah_number) {
        problems.push(`position ${p} does not belong to Ayah ${ayah.ayah_id}`);
        continue;
      }
      if (word.start_offset < cursor || word.end_offset <= word.start_offset) {
        problems.push(`word ${word.word_id} offsets are out of order`);
      } else if (ayah.display_text.slice(word.start_offset, word.end_offset) !== word.display_text) {
        problems.push(`word ${word.word_id} does not match its Ayah's display text`);
      }
      cursor = word.end_offset;
    }
    if (cursor > ayah.display_text.length) {
      problems.push(`Ayah ${ayah.ayah_id} word offsets exceed its text`);
    }
    expectedFirst = ayah.last_position + 1;
  }
  if (expectedFirst !== passage.words.length) {
    problems.push("Ayah ranges do not cover every word");
  }
  return problems;
}

/** Cuts one Ayah's verbatim display text into word and between-word segments. */
export function buildAyahSegments(ayah: PassageAyah, words: readonly PassageWord[]): Segment[] {
  const text = ayah.display_text;
  const segments: Segment[] = [];
  let cursor = 0;
  for (const word of words) {
    if (word.start_offset > cursor) {
      segments.push({ kind: "text", text: text.slice(cursor, word.start_offset) });
    }
    segments.push({
      kind: "word",
      text: text.slice(word.start_offset, word.end_offset),
      wordId: word.word_id,
      position: word.passage_word_index,
    });
    cursor = word.end_offset;
  }
  if (cursor < text.length) {
    segments.push({ kind: "text", text: text.slice(cursor) });
  }
  return segments;
}

/** Validates the response and builds the Surah-grouped view, preserving API order. */
export function buildPassageView(passage: PassageResponse): PassageView {
  const problems = validatePassage(passage);
  if (problems.length > 0) {
    throw new PassageIntegrityError(problems);
  }
  const groups: SurahGroupView[] = [];
  for (const ayah of passage.ayahs) {
    const words = passage.words.slice(ayah.first_position, ayah.last_position + 1);
    const view: AyahView = { ayah, segments: buildAyahSegments(ayah, words) };
    const current = groups[groups.length - 1];
    if (current && current.surahNumber === ayah.surah_number) {
      current.ayahs.push(view);
    } else {
      groups.push({ surahNumber: ayah.surah_number, ayahs: [view] });
    }
  }
  return {
    passageId: passage.passage_id,
    totalWords: passage.total_words,
    totalAyahs: passage.total_ayahs,
    groups,
  };
}
