// Tajweed assessment panel (Tajweed prototype, API-19).
//
// Shows the server's prototype results against the Quran word they concern. The
// wording is deliberately cautious: results are unvalidated length estimates, a
// "no issue detected" result never means the recitation is Tajweed-correct, and
// when nothing was analysed (TEST MODE, or no real recognition) the panel says so
// instead of showing anything that looks like an assessment.

import type { TajweedOutcome, TajweedResult } from "../api/contracts.ts";
import type { TajweedState } from "./recitationController.ts";

export const OUTCOME_LABELS: Record<TajweedOutcome, string> = {
  POSSIBLE_ISSUE: "Possible issue detected",
  NO_ISSUE_DETECTED: "No issue detected within this check",
  UNCERTAIN: "Uncertain: not enough audio evidence",
  NOT_ASSESSED: "Not assessed",
};

export const PROTOTYPE_NOTE =
  "Prototype: lengths are estimated from letter timing and compared with your own natural madds. " +
  "Not validated by qualified Tajweed teachers. \u201cNo issue detected\u201d does not mean the recitation is correct.";

/** "78:1:6" -> "Surah 78, Ayah 1, word 6". */
export function wordLabel(wordId: string): string {
  const [surah, ayah, word] = wordId.split(":");
  return surah && ayah && word ? `Surah ${surah}, Ayah ${ayah}, word ${word}` : wordId;
}

function countsLine(r: TajweedResult): string | null {
  // Only for a possible issue: long holds are not measured as true counts (study §5.4).
  if (r.outcome !== "POSSIBLE_ISSUE") return null;
  if (r.measured_counts === null || r.required_counts === null) return null;
  return `About ${r.measured_counts.toFixed(1)} counts measured; the rule needs ${r.required_counts}.`;
}

export function tajweedTally(results: readonly TajweedResult[]): Record<TajweedOutcome, number> {
  const tally: Record<TajweedOutcome, number> = {
    POSSIBLE_ISSUE: 0,
    NO_ISSUE_DETECTED: 0,
    UNCERTAIN: 0,
    NOT_ASSESSED: 0,
  };
  for (const r of results) tally[r.outcome] += 1;
  return tally;
}

export function TajweedPanel({ state, testMode }: { state: TajweedState; testMode: boolean }) {
  return (
    <section className="tajweed-panel" aria-labelledby="tajweed-panel-title">
      <h3 id="tajweed-panel-title">Tajweed check</h3>
      <TajweedBody state={state} testMode={testMode} />
    </section>
  );
}

function TajweedBody({ state, testMode }: { state: TajweedState; testMode: boolean }) {
  if (state.kind === "none") {
    return (
      <p className="tajweed-empty">
        {testMode
          ? "Not assessed: TEST MODE does not listen to your recitation, so there is nothing to check."
          : "Pause or stop to see the Tajweed check for the words recited so far."}
      </p>
    );
  }
  if (state.kind === "loading") {
    return (
      <p className="tajweed-loading" role="status">
        Loading the Tajweed check…
      </p>
    );
  }
  if (state.kind === "error") {
    return (
      <p className="tajweed-error" role="alert">
        {state.message} No assessment is shown.
      </p>
    );
  }
  const report = state.report;
  const notAssessed = Object.entries(report.rules_not_assessed);
  if (!report.available) {
    return (
      <>
        <p className="tajweed-unavailable" role="note">
          <strong>Not assessed.</strong> {report.reason?.includes("TAJWEED_ASSESSMENT_APPROVAL") ? "Timing measurements require a qualified review before grading." : report.reason}
        </p>
        <NotAssessedList entries={notAssessed} />
      </>
    );
  }
  const shown = report.results.filter((r) => r.outcome !== "NOT_ASSESSED" || r.rule !== "QALQALAH");
  return (
    <>
      <p className="tajweed-note">{PROTOTYPE_NOTE}</p>
      {shown.length === 0 ? (
        <p className="tajweed-empty">No checked rule has been reached in the recited words yet.</p>
      ) : (
        <ol className="tajweed-results">
          {shown.map((r, i) => (
            <li key={`${r.word_id}-${r.rule}-${i}`} className={`tajweed-result tajweed-${r.outcome}`} data-outcome={r.outcome}>
              <p className="tajweed-head">
                <span className="tajweed-rule">{r.rule_name}</span>
                <span className="tajweed-word">{wordLabel(r.word_id)}</span>
              </p>
              <p className="tajweed-outcome">{OUTCOME_LABELS[r.outcome]}</p>
              {countsLine(r) ? <p className="tajweed-counts">{countsLine(r)}</p> : null}
              <p className="tajweed-evidence">{r.evidence}</p>
              {r.outcome === "POSSIBLE_ISSUE" ? <p className="tajweed-guidance">Guidance: {r.guidance}</p> : null}
            </li>
          ))}
        </ol>
      )}
      <NotAssessedList entries={notAssessed} />
    </>
  );
}

function NotAssessedList({ entries }: { entries: [string, string][] }) {
  if (entries.length === 0) return null;
  return (
    <details className="tajweed-not-assessed">
      <summary>Not assessed by this prototype ({entries.length})</summary>
      <ul>
        {entries.map(([rule, why]) => (
          <li key={rule}>
            {rule.replaceAll("_", " ").toLowerCase()}: {why}
          </li>
        ))}
      </ul>
    </details>
  );
}
