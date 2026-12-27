// Test fixtures for the A3 reader tests.
//
// The Arabic strings here are SYNTHETIC: Arabic letter names with diacritics,
// chosen to exercise right-to-left text, combining marks and Unicode forms.
// They are not Quran text. Real canonical text is only ever served by the A2
// API from the frozen Tanzil source.

import type {
  PassageAyah,
  PassageResponse,
  PassageWord,
  SurahListResponse,
  SurahSummary,
  TextSource,
} from "../api/contracts.ts";

export const SOURCE: TextSource = {
  name: "Tanzil Quran Text (Uthmani)",
  version: "1.1",
  sha256: "0".repeat(64),
};

/** ALEF (U+0627) + MADDAH ABOVE (U+0653): NFC would compose this into U+0622. */
export const DECOMPOSED_MADDAH = "آ";

export interface FixtureAyah {
  surah: number;
  ayah: number;
  /** Full Ayah display text. */
  text: string;
  /** Tokens of `text` (split on single spaces) that are not words, e.g. a standalone mark. */
  nonWordTokens?: string[];
}

/** Builds an A2-shaped passage response with offsets derived from the fixture text. */
export function makePassage(passageId: string, ayahs: FixtureAyah[]): PassageResponse {
  const words: PassageWord[] = [];
  const ayahOut: PassageAyah[] = [];
  for (const item of ayahs) {
    const first = words.length;
    let offset = 0;
    let wordIndex = 0;
    for (const token of item.text.split(" ")) {
      if (!item.nonWordTokens?.includes(token)) {
        wordIndex += 1;
        words.push({
          passage_word_index: words.length,
          word_id: `${item.surah}:${item.ayah}:${wordIndex}`,
          surah_number: item.surah,
          ayah_number: item.ayah,
          word_index: wordIndex,
          display_text: token,
          start_offset: offset,
          end_offset: offset + token.length,
        });
      }
      offset += token.length + 1;
    }
    ayahOut.push({
      ayah_id: `${item.surah}:${item.ayah}`,
      surah_number: item.surah,
      ayah_number: item.ayah,
      display_text: item.text,
      first_position: first,
      last_position: words.length - 1,
    });
  }
  const firstAyah = ayahs[0];
  const lastAyah = ayahs[ayahs.length - 1];
  return {
    passage_id: passageId,
    start_surah: firstAyah.surah,
    start_ayah: firstAyah.ayah,
    end_surah: lastAyah.surah,
    end_ayah: lastAyah.ayah,
    total_ayahs: ayahOut.length,
    total_words: words.length,
    ayahs: ayahOut,
    words,
    source: SOURCE,
  };
}

/** A synthetic passage that crosses a Surah boundary (Surah 113 into 114). */
export function crossSurahPassage(): PassageResponse {
  return makePassage("113:4-114:2", [
    { surah: 113, ayah: 4, text: "أَلِفٌ بَاءٌ تَاءٌ" },
    { surah: 113, ayah: 5, text: `ثَاءٌ ۞ جِيمٌ ${DECOMPOSED_MADDAH}خِرٌ`, nonWordTokens: ["۞"] },
    { surah: 114, ayah: 1, text: "حَاءٌ خَاءٌ" },
    { surah: 114, ayah: 2, text: "دَالٌ" },
  ]);
}

/**
 * A Surah list shaped like API-10. Ayah counts are arbitrary test values except
 * Surah 1 (7) and 114 (6), so preset end Ayahs can be checked as derived from the list.
 */
export function surahList(options: { omit?: number[]; outOfScope?: number[] } = {}): SurahListResponse {
  const surahs: SurahSummary[] = [];
  for (let n = 1; n <= 114; n += 1) {
    if (options.omit?.includes(n)) continue;
    const ayahCount = n === 1 ? 7 : n === 114 ? 6 : 10 + (n % 7);
    const inScope = (n === 1 || n >= 78) && !options.outOfScope?.includes(n);
    surahs.push({ surah_number: n, ayah_count: ayahCount, in_mvp_scope: inScope });
  }
  return { surahs, source: SOURCE };
}

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}
