import { useState } from "react";
import type { AnalysisResult, ChordAlternative, ChordEvent } from "../types/contracts";
import { ChordDiagram } from "./ChordDiagram";

interface Props {
  result: AnalysisResult;
  currentTimeS: number;
  onSeek: (timeS: number) => void;
  onApplyCorrection: (chordId: string, alt: ChordAlternative) => Promise<void>;
}

export function ChordSheet({ result, currentTimeS, onSeek, onApplyCorrection }: Props) {
  const [editingChordId, setEditingChordId] = useState<string | null>(null);
  const { timeline } = result.metadata;
  const voicingByChord = new Map(result.voicings.map((v) => [v.chord_event_id, v]));

  const sections =
    timeline.sections.length > 0
      ? timeline.sections
      : [
          {
            id: "sec-1",
            label: "Section 1",
            start_s: 0,
            end_s: result.metadata.asset.duration_s,
            confidence: 0.5,
            is_neutral_label: true,
          },
        ];

  const topKey = timeline.key_hypotheses[0];
  const topTempo = timeline.tempo_hypotheses[0];
  const topMeter = timeline.meter_hypotheses[0];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
      <section className="card">
        <h2>Song Summary (Option A Progression Sheet)</h2>
        <div style={{ display: "flex", flexWrap: "wrap", gap: "1rem" }}>
          <span className="badge">
            Key: {topKey ? `${String(topKey.value)} (${Math.round(topKey.confidence * 100)}%)` : "uncertain"}
          </span>
          <span className="badge">
            Tempo: {topTempo?.value ? `${String(topTempo.value)} BPM` : "uncertain"}
          </span>
          <span className="badge">
            Meter: {topMeter ? String(topMeter.value) : "uncertain"}
          </span>
          <span className="badge">Tuning: Standard E-A-D-G-B-E (Recommendation)</span>
        </div>

        {result.strumming && (
          <div style={{ marginTop: "0.9rem", padding: "0.75rem", background: "#0f172a", borderRadius: 8 }}>
            <strong>Suggested Strumming Pattern (Recommendation):</strong>{" "}
            <code>{result.strumming.pattern}</code>
            <p className="muted" style={{ margin: "0.35rem 0 0" }}>
              {result.strumming.note}
            </p>
          </div>
        )}
      </section>

      {sections.map((sec) => {
        const secChords = result.chords.filter(
          (c) => c.end_s > sec.start_s && c.start_s < sec.end_s
        );
        return (
          <section key={sec.id} className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <h3 style={{ margin: 0 }}>{sec.label}</h3>
              <span className="muted">
                {sec.start_s.toFixed(1)}s – {sec.end_s.toFixed(1)}s
              </span>
            </div>

            {secChords.length === 0 ? (
              <p className="muted">No confident chord events in this interval.</p>
            ) : (
              <div
                style={{
                  display: "grid",
                  gridTemplateColumns: "repeat(auto-fill, minmax(150px, 1fr))",
                  gap: "0.75rem",
                  marginTop: "0.75rem",
                }}
              >
                {secChords.map((chord: ChordEvent) => {
                  const isActive = currentTimeS >= chord.start_s && currentTimeS < chord.end_s;
                  const lowConfidence = chord.confidence < 0.45;
                  return (
                    <div
                      key={chord.id}
                      onClick={() => onSeek(chord.start_s)}
                      style={{
                        padding: "0.65rem",
                        borderRadius: 10,
                        border: isActive
                          ? "2px solid #38bdf8"
                          : lowConfidence
                          ? "1px dashed #f59e0b"
                          : "1px solid #334155",
                        background: isActive ? "#0c4a6e44" : "#0f172a",
                        cursor: "pointer",
                      }}
                    >
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: "0.75rem" }}>
                        <span className="muted">{chord.start_s.toFixed(2)}s</span>
                        <span className="muted">
                          {Math.round(chord.confidence * 100)}%
                          {chord.is_user_edited ? " (edited)" : ""}
                        </span>
                      </div>

                      <div style={{ display: "flex", justifyContent: "center", margin: "0.35rem 0" }}>
                        <ChordDiagram label={chord.display_name} voicing={voicingByChord.get(chord.id)} />
                      </div>

                      {chord.alternatives.length > 0 && (
                        <div style={{ textAlign: "center" }}>
                          <button
                            type="button"
                            className="badge"
                            style={{ border: "none", cursor: "pointer", color: "#cbd5e1" }}
                            onClick={(e) => {
                              e.stopPropagation();
                              setEditingChordId(editingChordId === chord.id ? null : chord.id);
                            }}
                          >
                            {editingChordId === chord.id ? "Close" : "Alternatives / Edit"}
                          </button>
                        </div>
                      )}

                      {editingChordId === chord.id && (
                        <div
                          style={{ marginTop: "0.5rem", display: "flex", flexWrap: "wrap", gap: "0.25rem" }}
                          onClick={(e) => e.stopPropagation()}
                        >
                          {chord.alternatives.map((alt) => (
                            <button
                              key={alt.display_name}
                              type="button"
                              className="badge"
                              style={{ border: "1px solid #38bdf8", cursor: "pointer", color: "#f8fafc" }}
                              onClick={async () => {
                                await onApplyCorrection(chord.id, alt);
                                setEditingChordId(null);
                              }}
                            >
                              {alt.display_name} ({Math.round(alt.confidence * 100)}%)
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </section>
        );
      })}
    </div>
  );
}
