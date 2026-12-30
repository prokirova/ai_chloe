import {
  active, issue, leaf, native, uid, type Action, type Attachment, type Connection, type Issue,
  type Job, type JournalEvent, type Mode, type Port, type Profile, type Stream,
} from "./api";

export type Phase = "loading" | "ready" | "offline" | "error" | "stopped";
export interface State extends Connection {
  phase: Phase;
  sid: string;
  jobs: Job[];
  older: boolean;
  loading: boolean;
  focus: string;
  events: JournalEvent[];
  activity: boolean;
  busy: boolean;
  profile?: Profile;
  error?: Issue;
}

export function saved(key: string) {
  try { return localStorage.getItem("chloe." + key) || ""; } catch { return ""; }
}

export function save(key: string, value: string) {
  try { localStorage.setItem("chloe." + key, value); } catch { /* Private WebView storage may be disabled. */ }
}

const initial: State = {
  phase: "loading", port: 0, version: "", managed: false, canPickProject: false, models: [], projects: [],
  sessions: [], open: [], sid: "", focus: "", jobs: [], events: [], activity: false,
  loading: false, older: false, busy: false,
};

const network = new Set(["offline", "disconnected", "timeout", "wrongServer", "auth", "protocol"]);
const order = (a: Job, b: Job) => a.created - b.created;
const clock = (sid: string) => Number(saved("cursor." + sid)) || 0;

export function merge(jobs: Job[], rows: Job[]) {
  const values = new Map(jobs.map(job => [job.id, job]));
  for (const row of rows) {
    if ((values.get(row.id)?.updated ?? 0) <= row.updated) values.set(row.id, row);
  }
  return [...values.values()].sort(order);
}

function feed(sid: string) {
  const cursor = clock(sid);
  return {
    sid, subscription: uid(), received: cursor, applied: cursor,
    changes: new Set<string>(), session: false, reset: false, reading: false,
    ready: false, timer: 0, muted: "", journal: 0, before: "",
    started: Date.now() / 1000,
    lastCall: undefined as { jid: string; model: string; ok: boolean } | undefined,
  };
}
type Feed = ReturnType<typeof feed>;

export class Desktop {
  readonly port: Port;
  // Match style.css. When the panel floats over the chat, only open it on explicit request.
  readonly activityOverlay = window.matchMedia("(max-width: 1030px)");
  private state = initial;
  private listeners = new Set<() => void>();
  private unlisten?: () => void;
  private current?: Feed;
  private retry = 0;
  private heartbeat = 0;
  private attempts = 0;
  private generation = 0;
  private profileId = 0;
  private overviewId = 0;
  private pending = new Map<string, { key: string; request_id: string }>();

  constructor(port: Port = native) { this.port = port; }
  snapshot = () => this.state;
  subscribe = (fn: () => void) => {
    this.listeners.add(fn);
    return () => { this.listeners.delete(fn); };
  };

  private patch(update: Partial<State>) {
    this.state = { ...this.state, ...update };
    this.listeners.forEach(fn => fn());
  }

  private clearFeed() {
    const current = this.current;
    this.current = undefined;
    this.profileId++;
    this.overviewId++;
    if (current) {
      window.clearTimeout(current.timer);
      void this.port.call("unwatch", { subscription: current.subscription }).catch(() => undefined);
    }
  }

  dispose() {
    this.generation++;
    this.clearFeed();
    this.unlisten?.();
    this.unlisten = undefined;
    window.clearTimeout(this.retry);
    window.clearTimeout(this.heartbeat);
  }

  private disconnected(error: Issue) {
    if (this.state.phase === "stopped") return;
    this.dispose();
    const phase = ["offline", "disconnected", "timeout"].includes(error.code) ? "offline" : "error";
    this.patch({ phase, error, loading: false, busy: false });
    if (phase === "offline") {
      const ms = Math.min(15000, 700 * 2 ** this.attempts++);
      this.retry = window.setTimeout(() => void this.connect(false), ms);
    }
  }

  async connect(start = true) {
    this.dispose();
    const generation = this.generation;
    if (start) this.patch({ phase: "loading", error: undefined });
    try {
      const unlisten = await this.port.listen(this.handle);
      if (this.generation !== generation) return unlisten();
      this.unlisten = unlisten;
      const data = await this.port.call("connect", { start });
      if (this.generation !== generation) return;
      this.patch({ ...data, phase: "ready", error: undefined });
      const sid = saved("session");
      const session = data.sessions.find(row => row.id === sid) ?? data.sessions[0];
      if (session) await this.select(session.id);
      else await this.create();
      if (this.generation !== generation) return;
      this.attempts = 0;
      this.heartbeat = window.setTimeout(this.ping, 6000);
    } catch (error) {
      if (this.generation === generation) this.disconnected(issue(error));
    }
  }

  private ping = async () => {
    const epoch = this.generation;
    try {
      await this.refreshOverview();
      if (epoch === this.generation) this.heartbeat = window.setTimeout(this.ping, 6000);
    } catch (error) {
      if (epoch === this.generation) this.disconnected(issue(error));
    }
  };

  private async refreshOverview() {
    const id = ++this.overviewId;
    const data = await this.port.call("overview");
    if (id !== this.overviewId) return;
    const old = this.session;
    this.patch(data);
    if (this.current && !this.session) {
      if (data.sessions.length) await this.select(data.sessions[0].id);
      else { this.clearFeed(); this.patch({ sid: "", jobs: [], events: [], focus: "", activity: false }); }
    } else if (old?.model !== this.session?.model) void this.probe();
  }

  get session() { return this.state.sessions.find(row => row.id === this.state.sid); }

  async probe() {
    const model = this.session?.model;
    if (!model) return;
    const id = ++this.profileId;
    this.patch({ profile: { name: model, state: "loading" } });
    try {
      const profile = await this.port.call("profile", { model });
      if (this.profileId === id) this.patch({ profile });
    } catch (error) {
      if (this.profileId === id) {
        this.patch({ profile: { name: model, state: "error" } });
        this.report(error);
      }
    }
  }

  async select(sid: string, focus?: string) {
    if (this.state.phase !== "ready") return;
    this.clearFeed();
    const stream = this.current = feed(sid);
    const same = sid === this.state.sid;
    save("session", sid);
    this.patch({
      sid, focus: "", events: [], loading: true, profile: undefined, older: false,
      jobs: same ? this.state.jobs : [], activity: same && this.state.activity, error: undefined,
    });
    try {
      const { subscription, applied: after } = stream;
      await this.port.call("watch", { sid, subscription, after });
      if (stream !== this.current) return;
      const rows = await this.port.call("jobs", { sid });
      if (stream !== this.current) return;
      const open = this.state.open.filter(t => t.session_id === sid && !rows.some(j => j.id === t.id));
      const extra = await Promise.all(open.map(({ id: jid }) => this.port.call("job", { jid })));
      stream.before = rows.at(-1)?.id ?? "";
      const jobs = merge(rows, extra);
      const remembered = focus || saved("job." + sid);
      let job = (focus ? undefined : jobs.find(active)) || jobs.find(j => j.id === remembered);
      if (!job && remembered && !jobs.some(j => j.id === remembered)) {
        try {
          const prior = await this.port.call("job", { jid: remembered });
          if (prior.session_id === sid) {
            job = prior;
            jobs.push(prior);
            jobs.sort(order);
          }
        } catch (error) {
          if (issue(error).code !== "http404") throw error;
        }
      }
      if (stream !== this.current) return;
      job ??= jobs.at(-1);
      this.patch({ jobs, loading: false, older: rows.length === 50 });
      stream.ready = true;
      if (job) this.focus(job.id, Boolean(focus) && !this.activityOverlay.matches);
      void this.probe();
      this.schedule(stream);
    } catch (error) {
      if (stream === this.current) {
        this.patch({ loading: false });
        this.report(error);
      }
    }
  }

  private handle = ({ subscription, event, error, closed }: Stream) => {
    const stream = this.current;
    if (closed) return this.disconnected({ code: "disconnected" });
    if (!stream || subscription !== stream.subscription) return;
    if (error) {
      if (error === "http404") { void this.connect(false); return; }
      this.disconnected({ code: error });
      return;
    }
    if (!event || event.session_id !== stream.sid || event.id <= stream.received) return;
    stream.received = event.id;
    if (event.job_id) stream.changes.add(event.job_id);
    if (event.type === "model.finished" && event.time >= stream.started && event.job_id &&
        typeof event.data.ok === "boolean" && this.session) {
      stream.lastCall = { jid: event.job_id, model: this.session.model, ok: event.data.ok };
    }
    if (event.type.startsWith("session.") || event.type.startsWith("job.")) stream.session = true;
    if (event.type === "session.cleared") { stream.reset = true; stream.changes.clear(); }
    this.schedule(stream);
  };

  private schedule(stream: Feed) {
    if (!stream.ready || stream.reading || stream.timer || stream.applied === stream.received) return;
    stream.timer = window.setTimeout(() => {
      stream.timer = 0;
      void this.apply(stream);
    }, 60);
  }

  private async apply(stream: Feed) {
    if (stream !== this.current) return;
    stream.reading = true;
    const { received, session, reset, lastCall } = stream;
    stream.lastCall = undefined;
    const changed = [...stream.changes];
    stream.session = stream.reset = false;
    stream.changes.clear();
    try {
      if (session) await this.refreshOverview();
      if (stream !== this.current) return;
      // A large replay is reconciled from SQLite, never by repeating a mutation.
      const reload = reset || changed.length > 10;
      const rows = reload ? await this.port.call("jobs", { sid: stream.sid }) :
        await Promise.all(changed.map(jid => this.port.call("job", { jid })));
      if (stream !== this.current) return;
      if (reset) stream.before = rows.at(-1)?.id ?? "";
      const jobs = merge(reset ? [] : this.state.jobs, rows);
      const job = jobs.find(active) ?? jobs.at(-1);
      this.patch({ jobs, ...(reset ? { focus: "", events: [], activity: false, older: rows.length === 50 } : {}) });
      // Never infer model readiness from a replay, a previous profile or a cancelled call.
      if (lastCall && lastCall.model === this.session?.model && this.state.profile?.name === lastCall.model &&
          jobs.some(j => j.id === lastCall.jid && !["cancelled", "cancelling", "pausing", "paused"].includes(j.status))) {
        this.profileId++;
        this.patch({ profile: { ...this.state.profile, state: lastCall.ok ? "ready" : "error",
          detail: undefined, reason: "lastCall" } });
      }
      if (job && (reset || !this.state.focus || (active(job) && !this.state.jobs.some(
        other => other.id === this.state.focus && active(other)
      )))) this.focus(job.id);
      const selected = this.state.focus;
      if (selected && (reload || changed.includes(selected))) {
        await this.journal(stream, selected);
      }
      if (stream !== this.current) return;
      stream.applied = received;
      save("cursor." + stream.sid, String(received));
    } catch (error) {
      if (stream === this.current) {
        if (issue(error).code === "http404") void this.connect(false);
        else this.disconnected(issue(error));
      }
    } finally {
      stream.reading = false;
      if (stream === this.current) this.schedule(stream);
    }
  }

  private async journal(stream: Feed, jid: string) {
    const id = ++stream.journal;
    const events = this.state.events.slice();
    let after = events.at(-1)?.id ?? 0;
    while (true) {
      const batch = await this.port.call("activity", { jid, after });
      if (stream !== this.current || jid !== this.state.focus || id !== stream.journal) return;
      for (const e of batch) {
        if (e.job_id === jid && e.session_id === stream.sid && e.id > after) {
          after = e.id;
          events.push(e);
        }
      }
      if (batch.length < 100) break;
    }
    const job = this.state.jobs.find(j => j.id === jid);
    const action = events.some(e => e.type.startsWith("tool.") || e.type.startsWith("tests."));
    const reveal = !this.activityOverlay.matches && stream.muted !== jid && job && active(job) &&
      (job.approval || action || this.session?.project);
    this.patch({ events, ...(reveal ? { activity: true } : {}) });
  }

  focus(jid: string, show = false) {
    const stream = this.current;
    if (!stream) return;
    save("job." + stream.sid, jid);
    if (show) stream.muted = "";
    this.patch({ focus: jid, events: this.state.focus === jid ? this.state.events : [],
      activity: show || this.state.activity });
    void this.journal(stream, jid).catch(error => {
      if (this.current === stream && this.state.focus === jid) this.report(error);
    });
  }

  toggle() {
    if (this.current) this.current.muted = this.state.activity ? this.state.focus : "";
    this.patch({ activity: !this.state.activity });
  }

  report(error?: unknown) {
    const problem = error === undefined ? undefined : issue(error);
    if (problem && network.has(problem.code)) this.disconnected(problem);
    else this.patch({ error: problem });
  }

  private async mutate(action: () => Promise<void>) {
    if (this.state.busy || this.state.phase !== "ready") return false;
    const generation = this.generation;
    this.patch({ busy: true, error: undefined });
    try {
      await action();
      return true;
    } catch (error) {
      if (generation === this.generation) {
        if (this.current && issue(error).code === "http409") await this.select(this.current.sid);
        if (generation === this.generation) this.report(error);
      }
      return false;
    } finally {
      if (generation === this.generation) this.patch({ busy: false });
    }
  }

  private async createSession(project?: string) {
    const session = await this.port.call("create", project
      ? { project, title: leaf(project).slice(0, 150), model: this.session?.model, mode: "plan" } : {});
    this.overviewId++;
    this.patch({ sessions: [session, ...this.state.sessions.filter(s => s.id !== session.id)] });
    await this.select(session.id);
  }

  create(project?: string) {
    return this.mutate(() => this.createSession(project));
  }

  async pickProject() {
    if (!this.state.managed || !this.state.canPickProject) return false;
    const generation = this.generation;
    let opened = false;
    const ok = await this.mutate(async () => {
      const choice = await this.port.call("pickProject");
      if (!choice || generation !== this.generation) return;
      this.patch({ projects: choice.projects });
      await this.createSession(choice.project);
      opened = true;
    });
    return ok && opened;
  }

  private async change(sid: string, settings: { mode?: Mode; model?: string; title?: string }) {
    const session = await this.port.call("update", { sid, ...settings });
    this.overviewId++;
    this.patch({ sessions: this.state.sessions.map(row => row.id === session.id ? session : row) });
    if (sid === this.state.sid && settings.model) void this.probe();
  }

  update(settings: { mode?: Mode; model?: string; title?: string }) {
    return this.mutate(() => this.change(this.state.sid, settings));
  }

  // A lost POST response leaves the draft editable after reconnection. Clear
  // it only when SQLite has the original request id and the draft is unchanged.
  submittedDraft(text: string, attachments: Attachment[]) {
    const { sid, jobs, busy, phase, loading } = this.state;
    const pending = this.pending.get(sid);
    if (!pending || busy || loading || phase !== "ready" ||
        !jobs.some(job => job.request_id === pending.request_id)) return false;
    this.pending.delete(sid);
    return pending.key === JSON.stringify([text, attachments]);
  }

  submit(text: string, attachments: Attachment[] = []) {
    return this.mutate(async () => {
      const { sid, jobs } = this.state;
      const key = JSON.stringify([text, attachments]);
      const previous = this.pending.get(sid);
      const request_id = previous?.key === key ? previous.request_id : uid();
      this.pending.set(sid, { key, request_id });
      if (!jobs.length && this.session?.title === "Chloe" && !text.startsWith("/")) {
        await this.change(sid, { title: [...text.trim().split("\n")[0]].slice(0, 78).join("") });
      }
      const job = await this.port.call("submit", { sid, request_id, text, attachments });
      if (this.pending.get(sid)?.request_id === request_id) this.pending.delete(sid);
      if (sid === this.state.sid) {
        this.patch({ jobs: merge(this.state.jobs, [job]) });
        this.focus(job.id, !!this.session?.project && !this.activityOverlay.matches);
      }
    });
  }

  control(job: Job, op: Action, allow?: boolean) {
    return this.mutate(async () => {
      const jid = job.id;
      const data = op === "approval" ? { jid, allow, approval_id: job.approval?.id } : { jid };
      const row = await this.port.call(op, data);
      if (row.session_id === this.state.sid) {
        this.patch({ jobs: merge(this.state.jobs, [row]) });
        this.focus(jid, !this.activityOverlay.matches);
      }
    });
  }

  earlier() {
    const stream = this.current;
    return this.mutate(async () => {
      if (!stream?.before) return;
      const rows = await this.port.call("jobs", { sid: stream.sid, before: stream.before });
      if (stream === this.current) {
        stream.before = rows.at(-1)?.id ?? "";
        this.patch({ jobs: merge(this.state.jobs, rows), older: rows.length === 50 });
      }
    });
  }

  async stop() {
    const ok = await this.mutate(async () => { await this.port.call("stopServer"); });
    if (ok) {
      this.dispose();
      this.patch({ phase: "stopped", busy: false });
    }
    return ok;
  }
}
