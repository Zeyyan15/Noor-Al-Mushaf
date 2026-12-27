// Session summary shown after Stop. Every figure is a count of server answers or of
// captured audio; there are no accuracy percentages or proficiency scores.

import type { MistakeMark } from "./mistakeMarks.ts";
import type { SessionStats, TajweedState } from "./recitationController.ts";
import { tajweedTally } from "./TajweedPanel.tsx";

export function formatDuration(seconds: number): string {
  const whole = Math.round(seconds);
  const m = Math.floor(whole / 60);
  const s = whole % 60;
  return m > 0 ? `${m} min ${s} s` : `${s} s`;
}

export interface SessionSummaryProps {
  stats: SessionStats;
  mistakes: readonly MistakeMark[];
  tajweed: TajweedState;
  testMode: boolean;
}

export function SessionSummary({ stats, mistakes, tajweed, testMode }: SessionSummaryProps) {
  const uncertain = stats.statusCounts.UNCERTAIN ?? 0;
  const offPassage = stats.statusCounts.OFF_PASSAGE ?? 0;
  const byKind = (kind: MistakeMark["kind"]) => mistakes.filter((m) => m.kind === kind).length;
  const report = tajweed.kind === "ok" ? tajweed.report : null;
  const tally = report ? tajweedTally(report.results) : null;
  return (
    <section className="session-summary" aria-labelledby="session-summary-title">
      <h3 id="session-summary-title">Session summary</h3>
      {testMode ? (
        <p className="session-summary-test-mode">
          TEST MODE: these figures come from a prepared script, not from your recitation.
        </p>
      ) : null}
      <dl className="session-summary-list">
        <div>
          <dt>Passage</dt>
          <dd>{stats.passageId ?? "—"}</dd>
        </div>
        <div>
          <dt>Audio recorded</dt>
          <dd>{formatDuration(stats.audioSeconds)}</dd>
        </div>
        <div>
          <dt>Words tracked (confirmed positions)</dt>
          <dd>{stats.trackedPositions.length}</dd>
        </div>
        <div>
          <dt>Uncertain chunks (highlight kept)</dt>
          <dd>{uncertain}</dd>
        </div>
        <div>
          <dt>Off-passage chunks</dt>
          <dd>{offPassage}</dd>
        </div>
        <div>
          <dt>Possible text-level observations</dt>
          <dd>
            {mistakes.length} (not heard {byKind("skipped")}, unclear match {byKind("unclear")}, went back{" "}
            {byKind("restart")})
          </dd>
        </div>
        <div>
          <dt>Tajweed check</dt>
          <dd>
            {tajweed.kind === "loading"
              ? "loading…"
              : tajweed.kind === "error"
                ? "could not be loaded"
                : !report || !report.available
                  ? "not assessed"
                  : `rules checked: ${report.rules_assessed.length}; possible issues ${tally?.POSSIBLE_ISSUE ?? 0}, ` +
                    `no issue detected ${tally?.NO_ISSUE_DETECTED ?? 0}, uncertain ${tally?.UNCERTAIN ?? 0}`}
          </dd>
        </div>
        {report ? (
          <div>
            <dt>Rules not assessed</dt>
            <dd>{Object.keys(report.rules_not_assessed).length}</dd>
          </div>
        ) : null}
      </dl>
    </section>
  );
}
