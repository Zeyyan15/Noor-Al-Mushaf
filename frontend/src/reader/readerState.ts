// Reader state (Implementation Phase 1, A3): a pure reducer, tested without a DOM.

import type { SurahListResponse } from "../api/contracts.ts";
import type { PassagePreset, PassageView } from "./passageModel.ts";

export type SurahListState =
  | { status: "loading" }
  | { status: "error"; message: string }
  | { status: "ready"; data: SurahListResponse };

export type PassageState =
  | { status: "idle" }
  | { status: "loading"; preset: PassagePreset; requestId: number }
  | { status: "error"; preset: PassagePreset; message: string }
  | { status: "ready"; preset: PassagePreset; view: PassageView };

export interface ReaderState {
  surahs: SurahListState;
  passage: PassageState;
}

export type ReaderAction =
  | { type: "surahs/loading" }
  | { type: "surahs/loaded"; data: SurahListResponse }
  | { type: "surahs/failed"; message: string }
  | { type: "passage/requested"; preset: PassagePreset; requestId: number }
  | { type: "passage/loaded"; requestId: number; view: PassageView }
  | { type: "passage/failed"; requestId: number; message: string };

export const initialReaderState: ReaderState = {
  surahs: { status: "loading" },
  passage: { status: "idle" },
};

function isCurrentRequest(state: ReaderState, requestId: number): boolean {
  return state.passage.status === "loading" && state.passage.requestId === requestId;
}

export function readerReducer(state: ReaderState, action: ReaderAction): ReaderState {
  switch (action.type) {
    case "surahs/loading":
      return { ...state, surahs: { status: "loading" } };
    case "surahs/loaded":
      return { ...state, surahs: { status: "ready", data: action.data } };
    case "surahs/failed":
      return { ...state, surahs: { status: "error", message: action.message } };
    case "passage/requested":
      return {
        ...state,
        passage: { status: "loading", preset: action.preset, requestId: action.requestId },
      };
    case "passage/loaded":
      if (!isCurrentRequest(state, action.requestId) || state.passage.status !== "loading") {
        return state; // stale response from an earlier selection
      }
      return { ...state, passage: { status: "ready", preset: state.passage.preset, view: action.view } };
    case "passage/failed":
      if (!isCurrentRequest(state, action.requestId) || state.passage.status !== "loading") {
        return state;
      }
      return {
        ...state,
        passage: { status: "error", preset: state.passage.preset, message: action.message },
      };
  }
}
