import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState, type FormEvent } from "react";
import { Activity as Timeline, AlertCircle, ArrowDown, Cloud, FileText, Monitor, Paperclip, Send, Square, X } from "lucide-react";
import { active, leaf, resumable, type Attachment, type Job, type JournalEvent } from "./api";
import { Desktop, save, saved } from "./controller";
import { Locale, locale, useLocale, type Language } from "./i18n";
import { Activity, Controls, Permission, StatusLabel } from "./Activity";
import { ContextButton, Dialog, Header, Sidebar, type Options, type Page } from "./Navigation";
import { Evidence, Result } from "./Results";
import { FileBrowser, ProjectBar } from "./Workspace";
import { CopyButton, DeskContext, ErrorBox, IconButton, Satellite, useDesktop, useStateView } from "./shared";

function Network() {
  const desk = useDesktop();
  const { phase, error } = useStateView();
  const { t } = useLocale();
  if (phase === "ready")
    return error ? <ErrorBox error={error} dismiss={() => desk.report()} /> : null;
  if (phase === "loading") return <p className="server-loading" role="status">{t.phase.loading}…</p>;
  return <div className="network">
    {error ? <ErrorBox error={error} /> : <span>{t.server} · {t.phase[phase]}</span>}
    {phase === "offline" && <small>{t.reconnecting}</small>}
    <button className="secondary compact" onClick={() => void desk.connect()}>
      {phase === "stopped" ? t.startServer : t.reconnect}
    </button>
  </div>;
}

const Message = memo(function Message({ job, onFile, events, activity, connected }: {
  job: Job; onFile: (path: string) => void; events?: JournalEvent[]; activity: boolean; connected: boolean;
}) {
  const desk = useDesktop();
  const { t, date, time } = useLocale();
  const selected = events !== undefined;
  const ongoing = active(job);
  const working = job.status === "running" && connected;
  const partial = selected && job.status !== "succeeded" && !ongoing &&
    events.some(e => e.type === "checkpoint.saved" || (e.output && e.data.ok !== false));
  return <article id={"job-" + job.id} className="turn">
    <div className="question-bubble">
      <div className="question-text" dir="auto">{job.text || job.tool}</div>
      {job.attachments?.length > 0 && <div className="controls">
        {job.attachments.map(file => <button className="file-chip" key={file} title={file} onClick={() => onFile(file)}>
          <FileText /><span>{leaf(file)}</span>
        </button>)}
      </div>}
    </div>
    <div className="answer">
      <Satellite working={working} />
      <div className="answer-body">
        {job.status !== "succeeded" && <StatusLabel status={job.status} />}
        {job.preview && working && <div className="draft" dir="auto">
          <small>{t.provisional}</small><div>{job.preview}</div>
        </div>}
        {job.approval && job.status === "waiting_approval" && <Permission key={job.approval.id} job={job} />}
        {partial && <p className="partial"><AlertCircle />{t.partial}</p>}
        <Result job={job} />
        {selected && <Evidence events={events} onFile={onFile} />}
        {job.status === "interrupted" && <p className="muted">{t.interruptedHint}</p>}
        {(ongoing || resumable(job)) && <Controls job={job} />}
        <div className="answer-tools">
          <time title={date(job.created)}>{time(job.created)}</time>
          {job.result && <CopyButton text={job.result} />}
          <IconButton label={t.activity} aria-pressed={selected && activity}
            onClick={() => selected && activity ? desk.toggle() : desk.focus(job.id, true)}><Timeline /></IconButton>
        </div>
      </div>
    </div>
  </article>;
});

function Conversation({ onFile }: { onFile: (path: string) => void }) {
  const { t } = useLocale();
  const desk = useDesktop();
  const { jobs, older, loading, busy, phase, focus, events, activity } = useStateView();
  const ref = useRef<HTMLDivElement>(null);
  const pinned = useRef(true);
  const loadingEarlier = useRef(0);
  const [goDown, show] = useState(false);
  const bottom = () => {
    const box = ref.current!;
    box.scrollTop = box.scrollHeight;
    pinned.current = true;
    show(false);
  };
  useLayoutEffect(() => {
    const box = ref.current!;
    if (loadingEarlier.current) {
      box.scrollTop += box.scrollHeight - loadingEarlier.current;
      loadingEarlier.current = 0;
    } else if (pinned.current) bottom();
  }, [jobs, loading]);
  useEffect(() => {
    const box = ref.current!;
    const resize = new ResizeObserver(() => { if (pinned.current) bottom(); });
    if (box.firstElementChild) resize.observe(box.firstElementChild);
    return () => resize.disconnect();
  }, []);
  useEffect(() => {
    if (!loading && focus && jobs.length && jobs.at(-1)?.id !== focus)
      document.getElementById("job-" + focus)?.scrollIntoView({ block: "nearest" });
  }, [focus, loading]); // Only navigate when the user changes focus, never on a draft update.

  return <section className="conversation">
    <div className="scroll" ref={ref} onScroll={e => {
      const list = e.currentTarget;
      pinned.current = list.scrollHeight - list.scrollTop - list.clientHeight < 70;
      show(!pinned.current);
    }}>
      <div className={"content" + (!jobs.length ? " blank" : "")}>
        {older && <button className="earlier secondary compact" disabled={busy || phase !== "ready"}
          onClick={async () => {
            loadingEarlier.current = ref.current!.scrollHeight;
            if (!(await desk.earlier())) loadingEarlier.current = 0;
          }}>{t.earlier}</button>}
        {jobs.map(job => <Message key={job.id} job={job} onFile={onFile}
          events={focus === job.id ? events : undefined} activity={activity && focus === job.id}
          connected={phase === "ready"} />)}
        {jobs.length === 0 && <div className="greeting">
          <Satellite glow />
          {phase === "ready" && !loading ? <>
            <h1>{desk.session?.project ? leaf(desk.session.project) : t.greeting}</h1>
            <p>{desk.session?.project ? t.welcomeProject : t.welcome}</p>
          </> : <h1>{loading ? t.state.loading : "Chloe"}</h1>}
        </div>}
      </div>
    </div>
    {goDown && <IconButton className="bottom" label={t.next} onClick={bottom}><ArrowDown /></IconButton>}
  </section>;
}

interface Draft { text: string; files: Attachment[] }

function Chat({ open, draft, change }: { open: (page: Page) => void; draft: Draft; change: (patch: Partial<Draft>) => void }) {
  const desk = useDesktop();
  const { t } = useLocale();
  const { phase, busy, jobs, loading, models, profile } = useStateView();
  const [file, show] = useState<string>();
  const input = useRef<HTMLTextAreaElement>(null);
  const form = useRef<HTMLFormElement>(null);
  const job = jobs.find(active);
  const type = models.find(m => m.name === desk.session?.model)?.kind || profile?.kind;
  const cloud = type === "api" || type === "remote";
  const online = phase === "ready" && !!desk.session && !loading;
  const unavailable = online && !job && ["error", "unavailable"].includes(profile?.state ?? "");
  const prompt = desk.session?.project ? t.task : t.message;
  const canSend = online && !busy && !!draft.text.trim() && !job;
  useEffect(() => {
    if (desk.submittedDraft(draft.text, draft.files)) change({ files: [], text: "" });
  }, [desk, draft, jobs, busy, online, change]);
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    if (!canSend) return;
    if (await desk.submit(draft.text, draft.files)) {
      change({ files: [], text: "" });
      input.current?.focus();
    }
  };
  useLayoutEffect(() => {
    const field = input.current!;
    field.style.height = "auto";
    field.style.height = Math.min(148, field.scrollHeight) + "px";
  }, [draft.text]);
  return <>
    {desk.session?.project && <ProjectBar showFiles={() => show("")} />}
    <Network />
    <Conversation onFile={show} />
    <div className="composer-wrap">
      {unavailable && <button className="model-warning" onClick={() => open("model")}>
        <AlertCircle />{t.unavailableHint}
      </button>}
      <form className="composer" ref={form} onSubmit={submit}>
        {draft.files.length > 0 && <div className="controls attachments">
          {draft.files.map(item => <div key={item.path} className="file-chip">
            <button type="button" title={item.path} onClick={() => show(item.path)}><FileText />{leaf(item.path)}</button>
            <IconButton label={t.remove} onClick={() => change({ files: draft.files.filter(f => f.path !== item.path) })}><X /></IconButton>
          </div>)}
        </div>}
        <textarea ref={input} placeholder={prompt} aria-label={prompt} rows={1} value={draft.text}
          disabled={!online} readOnly={busy} dir="auto" onChange={e => change({ text: e.target.value })}
          onKeyDown={e => {
            if (e.key === "Enter" && !e.nativeEvent.isComposing && !e.shiftKey) {
              e.preventDefault();
              if (canSend) form.current?.requestSubmit();
            }
          }} />
        <div className="composer-bottom">
          <IconButton className="attach" label={t.attachment} disabled={!online || busy} onClick={() => show("")}>
            <Paperclip />
          </IconButton>
          {online && <ContextButton open={open} />}
          <span className="spacer" />
          {online && type && type !== "unknown" && <span className="device">
            {cloud ? <Cloud /> : <Monitor />}{cloud ? t.consentHint : t.onDevice}
          </span>}
          {job ?
            <IconButton className="send" label={t.stopTask}
              disabled={!online || busy || job.status === "cancelling" || job.status === "pausing"}
              onClick={() => void desk.control(job, "cancel")}><Square /></IconButton> :
            <button className="icon-button send" type="submit" aria-label={t.send} disabled={!canSend} title={t.newLine}><Send /></button>}
        </div>
      </form>
    </div>
    {file !== undefined && <FileBrowser initialPath={file} attachments={draft.files} close={() => show(undefined)}
      add={item => change({ files: [...draft.files.filter(f => f.path !== item.path), item] })} />}
  </>;
}

function Shell(options: Options) {
  const state = useStateView();
  const [page, set] = useState<Page>();
  const [menu, show] = useState(false);
  const [drafts, persist] = useState<Record<string, Draft>>({});
  const draft = drafts[state.sid] || { text: "", files: [] };
  const activeJobs = [...state.open.filter(task => task.session_id !== state.sid), ...state.jobs];
  const working = state.phase === "ready" && activeJobs.some(task => task.status === "running");
  const open = (next: Page) => { show(false); set(next); };
  useEffect(() => {
    const escape = (e: KeyboardEvent) => { if (e.key === "Escape") show(false); };
    window.addEventListener("keydown", escape);
    return () => window.removeEventListener("keydown", escape);
  }, []);
  return <div className={["shell", state.activity && "with-activity", menu && "show-sidebar",
    !options.motion && "no-motion"].filter(Boolean).join(" ")}>
    {menu && <div className="veil" onClick={() => show(false)} />}
    <Sidebar open={open} working={working} hide={() => show(false)} />
    <main>
      <Header open={open} menu={() => show(true)} />
      <Chat key={state.sid} draft={draft} open={open} change={patch => persist(current => ({
        ...current, [state.sid]: { ...draft, ...patch },
      }))} />
    </main>
    {state.activity && <Activity />}
    {page && <Dialog page={page} close={() => set(undefined)} {...options} />}
  </div>;
}

export function App({ desk }: { desk: Desktop }) {
  const [language, setLanguage] = useState<Language>(() => saved("language") === "en" ? "en" : "ru");
  const [motion, setMotion] = useState(() => saved("motion") !== "off");
  const dictionary = useMemo(() => locale(language), [language]);
  useEffect(() => { document.documentElement.lang = language; save("language", language); }, [language]);
  useEffect(() => { save("motion", motion ? "on" : "off"); }, [motion]);
  useEffect(() => { void desk.connect(); return () => desk.dispose(); }, [desk]);
  return <DeskContext.Provider value={desk}>
    <Locale.Provider value={dictionary}>
      <Shell motion={motion} setMotion={setMotion} setLanguage={setLanguage} />
    </Locale.Provider>
  </DeskContext.Provider>;
}
