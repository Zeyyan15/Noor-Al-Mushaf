// Display preferences (Implementation Phase 1, A11; D-038 rule 4): text size and
// contrast only. They change CSS (font size, colours), never the Quran text.
// Before opt-in they live only in this browser's local storage (D-038 rule 3).

export const TEXT_SIZES = ["small", "medium", "large", "x-large"] as const;
export const CONTRASTS = ["standard", "high"] as const;
export type TextSize = (typeof TEXT_SIZES)[number];
export type Contrast = (typeof CONTRASTS)[number];

export interface DisplayPreferences {
  textSize: TextSize;
  contrast: Contrast;
}

export const DEFAULT_PREFERENCES: DisplayPreferences = { textSize: "medium", contrast: "standard" };

export const TEXT_SIZE_LABELS: Record<TextSize, string> = {
  small: "Small",
  medium: "Medium",
  large: "Large",
  "x-large": "Extra large",
};
export const CONTRAST_LABELS: Record<Contrast, string> = { standard: "Standard", high: "High contrast" };

/** The minimal Storage surface used here (window.localStorage satisfies it). */
export interface KeyValueStore {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export const PREFERENCES_KEY = "noor.displayPreferences.v1";

export function isTextSize(value: unknown): value is TextSize {
  return typeof value === "string" && (TEXT_SIZES as readonly string[]).includes(value);
}

export function isContrast(value: unknown): value is Contrast {
  return typeof value === "string" && (CONTRASTS as readonly string[]).includes(value);
}

/** Saved local preferences, or the defaults if none are saved or they are not valid. */
export function loadLocalPreferences(store: KeyValueStore | null): DisplayPreferences {
  if (!store) return DEFAULT_PREFERENCES;
  try {
    const raw = store.getItem(PREFERENCES_KEY);
    if (!raw) return DEFAULT_PREFERENCES;
    const value = JSON.parse(raw) as Partial<DisplayPreferences>;
    return {
      textSize: isTextSize(value.textSize) ? value.textSize : DEFAULT_PREFERENCES.textSize,
      contrast: isContrast(value.contrast) ? value.contrast : DEFAULT_PREFERENCES.contrast,
    };
  } catch {
    return DEFAULT_PREFERENCES;
  }
}

export function saveLocalPreferences(store: KeyValueStore | null, prefs: DisplayPreferences): void {
  try {
    store?.setItem(PREFERENCES_KEY, JSON.stringify(prefs));
  } catch {
    // Storage full or blocked: the setting still applies for this visit.
  }
}

/** Attributes for the app root; CSS maps them to a font scale and a colour scheme. */
export function displayAttributes(prefs: DisplayPreferences): { "data-text-size": TextSize; "data-contrast": Contrast } {
  return { "data-text-size": prefs.textSize, "data-contrast": prefs.contrast };
}

/** The browser's local storage, or null where it is unavailable (private mode, tests). */
export function browserStore(): KeyValueStore | null {
  try {
    return typeof window !== "undefined" && window.localStorage ? window.localStorage : null;
  } catch {
    return null;
  }
}
