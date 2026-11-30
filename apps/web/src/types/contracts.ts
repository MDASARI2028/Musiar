export type AnalysisMode = "chords" | "tab";

export type JobStatus =
  | "queued"
  | "validating"
  | "decoding"
  | "analysing"
  | "separating"
  | "transcribing"
  | "arranging"
  | "rendering"
  | "completed"
  | "failed"
  | "cancelled";

export interface JobError {
  code: string;
  message: string;
  details: Record<string, unknown>;
}

export interface Job {
  job_id: string;
  status: JobStatus;
  phase: string;
  progress: number;
  mode: AnalysisMode;
  filename: string;
  tuning: number[];
  capo: number;
  created_at: string;
  updated_at: string;
  error: JobError | null;
}

export interface AssetMetadata {
  duration_s: number;
  original_sample_rate: number;
  channels: number;
  codec: string;
  file_size_bytes: number;
  peak_amplitude: number;
  is_clipping: boolean;
}

export interface Hypothesis {
  value: unknown;
  confidence: number;
  source: string;
}

export interface SectionCandidate {
  id: string;
  label: string;
  start_s: number;
  end_s: number;
  confidence: number;
  is_neutral_label: boolean;
}

export interface AnalysisMetadata {
  schema_version: string;
  asset: AssetMetadata;
  timeline: {
    primary_unit: "seconds";
    beats_s: number[];
    downbeats_s: number[];
    tempo_hypotheses: Hypothesis[];
    meter_hypotheses: Hypothesis[];
    key_hypotheses: Hypothesis[];
    sections: SectionCandidate[];
  };
}

export interface ChordAlternative {
  display_name: string;
  root_pc: number;
  quality: string;
  confidence: number;
}

export interface ChordEvent {
  id: string;
  start_s: number;
  end_s: number;
  start_beat: number | null;
  end_beat: number | null;
  root_pc: number;
  quality: string;
  extensions: string[];
  bass_midi: number | null;
  inversion: number;
  display_name: string;
  confidence: number;
  alternatives: ChordAlternative[];
  provenance: unknown[];
  is_user_edited?: boolean;
}

export interface ChordVoicing {
  chord_event_id: string;
  tuning: number[];
  capo: number;
  frets: number[];
  fingers: number[];
  position_name: string;
  voice_leading_cost: number;
  is_recommended: boolean;
}

export interface StrummingRecommendation {
  pattern: string;
  meter: string;
  bpm: number | null;
  note: string;
  is_recommendation: true;
}

export interface VocalActivitySegment {
  id: string;
  start_s: number;
  end_s: number;
  label: "singing_lead" | "instrumental" | "spoken_or_rap" | "uncertain";
  confidence: number;
  singing_prob: number;
  source: string;
}

export interface SourceNoteEvent {
  id: string;
  onset_s: number;
  offset_s: number;
  pitch_midi: number;
  source: string;
  role: string;
  segment_type: "vocal_led" | "instrumental_led" | "spoken_or_rap" | "uncertain";
  confidence: number;
}

export interface ArrangementEvent {
  source_note_id: string;
  pitch_midi: number;
  string: number;
  fret_relative_to_capo: number;
  absolute_fret: number;
  left_hand_finger: number | null;
  onset_s: number;
  offset_s: number;
  role: string;
  technique: string | null;
  octave_shift: number;
  confidence: number;
}

export interface AudioStemInfo {
  name: string;
  label: string;
  description: string;
  url: string;
}

export interface AnalysisResult {
  schema_version: string;
  job_id: string;
  mode: AnalysisMode;
  metadata: AnalysisMetadata;
  chords: ChordEvent[];
  voicings: ChordVoicing[];
  strumming: StrummingRecommendation | null;
  vocal_activity: VocalActivitySegment[];
  source_notes: SourceNoteEvent[];
  tab_arrangement: ArrangementEvent[];
  alphatex: string | null;
  available_stems: AudioStemInfo[];
  processing_summary: string[];
  limitations: string[];
}

export interface ModelCapability {
  id: string;
  purpose: string;
  status: "ready" | "not_configured" | "blocked";
  reason: string;
  license_status: string;
}

export interface CapabilitiesResponse {
  schema_version: string;
  compute_device: string;
  available_modes: AnalysisMode[];
  supported_formats: string[];
  max_upload_mb: number;
  max_duration_seconds: number;
  models: ModelCapability[];
}
