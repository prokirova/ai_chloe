import { vi } from "vitest";
import { active, type Connection, type Job, type JournalEvent, type Port, type Session, type Stream } from "../src/api";
import { Desktop } from "../src/controller";

export const sid = "a".repeat(32);
const session: Session = {
  id: sid, model: "llama", mode: "chat", project: null, title: "Chloe", created: 1700000000,
};

export function job(props: Partial<Job> = {}): Job {
  return {
    id: "b".repeat(32), session_id: sid, created: 1700000001, updated: 1700000002, task_id: null,
    status: "running", attempt: 1, request_id: null, text: "Заказ №5", tool: null, approval: null,
    result: null, preview: "", attachments: [], ...props,
  };
}

export function event(id: number, type: string, data: JournalEvent["data"] = {}): JournalEvent {
  return { id, type, time: Date.now() / 1000, session_id: sid, job_id: job().id, data };
}

export function fixture(initial: Job[] = []) {
  const connection: Connection = {
    port: 8765, managed: true, canPickProject: true, version: "test", projects: [], open: [],
    sessions: [{...session}],
    models: [
      { name: "llama", provider: "llama", model: "Local GGUF", kind: "local" },
      { name: "zai", provider: "zai", model: "Test API", kind: "api", host: "provider.invalid" },
    ],
  };
  const state = { jobs: initial, events: [] as JournalEvent[], sub: "", onStream: (_s: Stream) => {},
    folder: null as string | null };
  const open = vi.fn(async (_url: string) => {});
  const overview = () => ({ sessions: [...connection.sessions], open: state.jobs.filter(active) });
  const call = vi.fn(async (op: string, data: Record<string, unknown> = {}) => {
    switch (op) {
      case "connect": return { ...connection, ...overview() };
      case "overview": return overview();
      case "pickProject": {
        if (!state.folder) return null;
        if (!connection.projects.includes(state.folder)) connection.projects.push(state.folder);
        return { project: state.folder, projects: [...connection.projects] };
      }
      case "create": {
        const row = { ...session, ...data, id: "c".repeat(32) };
        connection.sessions.unshift(row);
        return row;
      }
      case "profile": return {
        ...connection.models.find(m => m.name === data.model),
        state: data.model === "llama" ? "unavailable" : "unverified",
      };
      case "jobs": {
        const index = data.before ? state.jobs.findIndex(row => row.id === data.before) : state.jobs.length;
        return state.jobs.slice(Math.max(0, index - 50), index).reverse();
      }
      case "job": {
        const item = state.jobs.find(row => row.id === data.jid);
        if (!item) throw { code: "http404" };
        return item;
      }
      case "activity": return state.events.filter(e => e.job_id === data.jid && e.id > Number(data.after)).slice(0, 100);
      case "watch": state.sub = String(data.subscription); return null;
      case "unwatch": return null;
      case "update": return connection.sessions[0] = { ...connection.sessions[0], ...data };
      case "approval":
        return state.jobs[0] = { ...state.jobs[0], approval: null, status: data.allow ? "running" : "failed" };
      case "submit": {
        const item = job({ text: String(data.text), request_id: String(data.request_id) });
        state.jobs.push(item);
        return item;
      }
      default: throw Error("Unexpected IPC operation " + op);
    }
  });
  const port: Port = {
    call: call as Port["call"], open,
    listen: async handler => {
      state.onStream = handler;
      return () => { state.onStream = () => {}; };
    },
  };
  function emit(e: JournalEvent) {
    state.events.push(e);
    state.onStream({ subscription: state.sub, event: e });
  }
  return { desk: new Desktop(port), port, open, call, state, connection, emit };
}
