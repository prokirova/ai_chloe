import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

export type Mode = "chat" | "plan" | "build" | "debug" | "review";
export type Status = "queued" | "running" | "waiting_approval" | "pausing" | "cancelling" |
  "paused" | "interrupted" | "succeeded" | "failed" | "cancelled";
export type ModelState = "ready" | "loading" | "error" | "unavailable" | "on_demand" | "unverified";

export interface Session {
  id: string;
  title: string;
  project: string | null;
  mode: Mode;
  model: string;
  created: number;
}
export interface Model {
  name: string;
  provider: string;
  model: string;
  kind: "local" | "api" | "remote" | "unknown";
  host?: string | null;
}
export interface Profile extends Partial<Model> {
  name: string;
  state: ModelState;
  reason?: string;
  detail?: string;
}
export interface Approval {
  id: string;
  question: string;
  expires: number;
  kind?: "action" | "cloud" | "patch" | "restore" | "tests" | "command";
  preview?: string;
  checkpoint?: number;
  host?: string;
  paths?: string[];
}
export interface Task {
  id: string;
  session_id: string;
  status: Status;
  updated: number;
}
export interface Job extends Task {
  created: number;
  task_id: number | null;
  attempt: number;
  request_id: string | null;
  text: string | null;
  tool: string | null;
  attachments: string[];
  approval: Approval | null;
  result: string | null;
  preview: string;
}
export interface Evidence {
  path?: string | null;
  output: string;
  truncated: number;
}
export interface JournalEvent {
  id: number;
  job_id: string | null;
  session_id: string;
  time: number;
  type: string;
  data: {
    name?: string; ok?: boolean; allow?: boolean; approval_id?: string; number?: number;
    code?: number; seconds?: number; attempt?: number; resumed?: boolean;
  };
  output?: Evidence;
}
export interface Stream {
  subscription?: string;
  event?: JournalEvent;
  error?: string;
  closed?: boolean;
}
export interface Overview {
  sessions: Session[];
  open: Task[];
}
export interface Connection extends Overview {
  projects: string[];
  models: Model[];
  port: number;
  version: string;
  managed: boolean;
  canPickProject: boolean;
}
export interface Entry {
  name: string;
  path: string;
  directory: boolean;
}
export interface FileView {
  root: string;
  path: string;
  entries?: Entry[];
  total?: number;
  kind?: "table" | "text";
  content?: string;
  revision?: string;
}
export interface Attachment {
  path: string;
  revision: string;
}
export interface HistoryRow {
  id: number;
  role: string;
  content: string;
}
export interface Issue {
  code: string;
  detail?: string;
}

export type Action = "pause" | "resume" | "cancel" | "approval";
type Responses = {
  connect: Connection;
  stopServer: { status: "stopping" };
  overview: Overview;
  profile: Profile;
  pickProject: { project: string; projects: string[] } | null;
  create: Session;
  update: Session;
  jobs: Job[];
  job: Job;
  activity: JournalEvent[];
  history: HistoryRow[];
  submit: Job;
  files: FileView;
  watch: null;
  unwatch: null;
} & Record<Action, Job>;

export interface Port {
  call<K extends keyof Responses>(op: K, data?: object): Promise<Responses[K]>;
  listen(handler: (stream: Stream) => void): Promise<() => void>;
  open(url: string): Promise<void>;
}

export const native: Port = {
  call: (op, data = {}) => invoke("request", { op, data }),
  listen: (handler) => listen<Stream>("chloe:event", ({ payload }) => handler(payload)),
  open: (url) => invoke("open_link", { url }),
};

export const active = (task: Task) =>
  ["queued", "running", "waiting_approval", "pausing", "cancelling"].includes(task.status);
export const resumable = (job: Job) =>
  ["paused", "failed", "interrupted"].includes(job.status) && (job.task_id !== null || job.attempt === 0);

export function issue(error: unknown): Issue {
  if (error && typeof error === "object" && "code" in error && typeof error.code === "string")
    return error as Issue;
  return { code: "runtime", detail: error instanceof Error ? error.message : String(error) };
}

export const leaf = (path: string) => path.split(/[/\\]/).filter(Boolean).at(-1) ?? path;
// getRandomValues also works on WebKit custom-protocol origins.
export const uid = () => Array.from(crypto.getRandomValues(new Uint8Array(16)),
  byte => byte.toString(16).padStart(2, "0")).join("");
