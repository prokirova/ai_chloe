import { useEffect, useState } from "react";
import {
  Activity, ChevronDown, ChevronRight, Cloud, Folder, FolderOpen, History, Layers, Menu, MessageSquare, Monitor,
  PanelRightOpen, Pencil, Plus, RefreshCw, Settings, X,
} from "lucide-react";
import { active, issue, leaf, type HistoryRow, type Issue, type Model, type Task } from "./api";
import { languages, useLocale, type Language } from "./i18n";
import { Dot, ErrorBox, IconButton, Modal, Satellite, useDesktop, useStateView } from "./shared";
import { StatusLabel } from "./Activity";

export type Page = "settings" | "projects" | "history" | "tasks" | "rename" | "local" | "cloud" | "model";
type Open = (page: Page) => void;
type Close = { close: () => void };

export function Sidebar({ open, working, hide }: { open: Open; working: boolean; hide: () => void }) {
  const { t, title, count, date } = useLocale();
  const desk = useDesktop();
  const { sid, sessions, phase, busy, open: tasks, jobs } = useStateView();
  const list = [...tasks.filter(row => row.session_id !== sid), ...jobs.filter(active)];
  const n = list.filter(active).length;
  const locked = phase !== "ready" || busy;
  return <aside className="sidebar violet-edge" aria-label="Chloe">
    <div className="brand"><Satellite glow working={working} /><strong>Chloe</strong>
      <IconButton className="mobile-only" label={t.close} onClick={hide}><X /></IconButton>
    </div>
    <button className="primary full new-chat" disabled={locked} onClick={() => { hide(); void desk.create(); }}>
      <Plus />{t.newChat}
    </button>
    <button className="nav" onClick={() => open("projects")}><Layers />{t.projects}</button>
    <div className="divider" />
    <div className="eyebrow">{t.history}</div>
    <nav className="sessions" aria-label={t.history}>
      {!sessions.length && <small>{t.noChats}</small>}
      {sessions.map(row => {
        const task = list.find(task => task.session_id === row.id && active(task));
        return <button key={row.id} className="nav" aria-current={sid === row.id} disabled={locked}
          title={title(row) + "\n" + (row.project || date(row.created))}
          onClick={() => { hide(); if (sid !== row.id) void desk.select(row.id); }}>
          {row.project ? <Folder /> : <MessageSquare />}
          <span>{title(row)}</span>
          {task && <Dot state={task.status} />}
        </button>;
      })}
    </nav>
    <div className="side-foot">
      <button className="tasks-link" onClick={() => open("tasks")}>
        {n ? <Dot state={list.some(j => j.status === "waiting_approval") ? "waiting_approval" : "running"} /> : <Activity />}
        {n ? count(n, t.numberOfTasks) : t.noTasks}
      </button>
      <div className="divider" />
      <button className="nav" onClick={() => open("settings")}><Settings />{t.settings}</button>
      <button className="connection" onClick={() => open("settings")} title={t.server}>
        <Dot state={phase}/>{t.server} · {t.phase[phase]}
      </button>
    </div>
  </aside>;
}

export function Header({ open, menu }: { open: Open; menu: () => void }) {
  const { t, title } = useLocale();
  const desk = useDesktop();
  const { profile, models, phase, activity, events, jobs, focus } = useStateView();
  const session = desk.session;
  const model = models.find(m => m.name === session?.model) || profile;
  const local = model?.kind === "local";
  const cloud = model?.kind === "api" || model?.kind === "remote";
  const last = events.findLast(e => e.type === "model.started" || e.type === "model.finished");
  const generating = last?.type === "model.started" && jobs.some(j => j.id === focus && j.status === "running");
  const state = phase !== "ready" ? "unverified" : generating ? "loading" : profile?.state || "loading";
  const disabled = !session || phase !== "ready";
  return <header className="top">
    <div className="heading">
      <IconButton className="mobile-only" label={t.showMenu} onClick={menu}><Menu /></IconButton>
      <button className="title" disabled={disabled} aria-label={t.rename} title={title(session)} onClick={() => open("rename")}>
        <span>{title(session)}</span><Pencil />
      </button>
    </div>
    <div className="model-bar">
      <div className="segments" role="group" aria-label={t.provider}>
        <button disabled={disabled} aria-pressed={local} onClick={() => open("local")}><Monitor />{t.local}</button>
        <button disabled={disabled} aria-pressed={cloud} onClick={() => open("cloud")}><Cloud />{t.cloud}</button>
      </div>
      <button className="profile" aria-label={t.pickModel} title={model?.model || session?.model}
        disabled={disabled} onClick={() => open("model")}>
        <Dot state={state} />
        <span>{model?.model || session?.model || t.model}</span>
        <span className="model-status">· {t.state[state]}</span><ChevronDown />
      </button>
      {!activity && <IconButton className="toggle-activity" label={t.expand}
        onClick={() => desk.toggle()}><PanelRightOpen /></IconButton>}
    </div>
  </header>;
}

function Models({ page, close }: Close & { page: Page }) {
  const { t } = useLocale();
  const desk = useDesktop();
  const { profile, models, jobs, busy, phase } = useStateView();
  const current = desk.session?.model;
  const available = [...models];
  if (profile?.kind && profile.model && !models.some(m => m.name === current)) available.unshift(profile as Model);
  const groups = page === "model" ? ["local", "cloud"] : [page];
  const reason = profile?.reason && t.reason[profile.reason as keyof typeof t.reason];
  const locked = busy || phase !== "ready" || jobs.some(active);
  return <Modal title={t.pickModel} close={close}>
    {profile && <div className="model-info">
      <div className="strip">
        <Dot state={profile.state} /><strong>{profile.model || current}</strong>
        <span>{t.state[profile.state]}</span>
        <IconButton label={t.check} disabled={profile.state === "loading"} onClick={() => void desk.probe()}>
          <RefreshCw />
        </IconButton>
      </div>
      {reason && <p>{reason}</p>}
      {profile.detail && <details><summary>{t.details}</summary><pre>{profile.detail}</pre></details>}
    </div>}
    {groups.map(group => {
      const local = group === "local";
      const rows = available.filter(model => local ? model.kind === "local" : model.kind !== "local");
      return <section className="model-list" key={group}>
        <h3>{local ? <Monitor /> : <Cloud />}{local ? t.local : t.cloud}</h3>
        <p>{local ? t.localHint : t.cloudHint}</p>
        {rows.map(model => <button className="choice" key={model.name}
          aria-pressed={current === model.name} disabled={locked || model.kind === "unknown"}
          onClick={async () => { if (current === model.name || await desk.update({ model: model.name })) close(); }}>
          <span><strong>{model.name}</strong>
            <small>{[model.provider, model.model === model.name ? "" : model.model, model.host].filter(Boolean).join(" · ")}</small>
          </span><ChevronRight />
        </button>)}
      </section>;
    })}
  </Modal>;
}

function Projects({ close }: Close) {
  const { t, title } = useLocale();
  const desk = useDesktop();
  const { projects, sessions, phase, busy, managed, canPickProject, error } = useStateView();
  const disabled = phase !== "ready" || busy;
  return <Modal title={t.projects} close={close}>
    {managed && canPickProject ? <>
      <p>{t.projectHint}</p>
      <button className="primary pick-project" disabled={disabled}
        onClick={async () => { if (await desk.pickProject()) close(); }}>
        <FolderOpen />{t.pickProject}
      </button>
    </> : <p>{projects.length ? t.serverProjects : t.noProjects}</p>}
    {error && <ErrorBox error={error} dismiss={() => desk.report()} />}
    {projects.length > 0 && <h3 className="project-list-title">{t.projectFolders}</h3>}
    {projects.map(project => <div className="project-item" key={project}>
      <button className="choice" disabled={disabled} onClick={async () => { if (await desk.create(project)) close(); }}>
        <Folder /><span><strong>{leaf(project)}</strong><small>{project}</small></span><Plus />
      </button>
      {sessions.filter(s => s.project === project).map(row =>
        <button className="nav" key={row.id} disabled={disabled}
          onClick={() => { close(); void desk.select(row.id); }}>
          <MessageSquare /><span>{title(row)}</span><small>{t.mode[row.mode]}</small>
        </button>)}
    </div>)}
  </Modal>;
}

function Tasks({ close }: Close) {
  const { t, title, date } = useLocale();
  const desk = useDesktop();
  const { open, sessions, phase, jobs, sid } = useStateView();
  const rows: Task[] = [...open.filter(task => task.session_id !== sid),
    ...jobs.filter(job => active(job) || ["paused", "interrupted"].includes(job.status))];
  return <Modal title={t.tasks} close={close}>
    {!rows.length && <p>{t.noTasks}</p>}
    {[true, false].map(running => {
      const group = rows.filter(row => active(row) === running);
      return group.length > 0 && <section className="task-list" key={String(running)}>
        <h3>{running ? t.running : t.unfinished}</h3>
        {group.map(task => <button className="choice" key={task.id} disabled={phase !== "ready"}
          onClick={() => { close(); void desk.select(task.session_id, task.id); }}>
          <span><strong>{title(sessions.find(row => row.id === task.session_id))}</strong>
            <small>{date(task.updated)}</small></span>
          <StatusLabel status={task.status} />
        </button>)}
      </section>;
    })}
  </Modal>;
}

function HistoryView({ close }: Close) {
  const { t } = useLocale();
  const desk = useDesktop();
  const { sid } = useStateView();
  const [rows, set] = useState<HistoryRow[]>([]);
  const [before, earlier] = useState<number>();
  const [more, again] = useState(false);
  const [error, fail] = useState<Issue>();
  useEffect(() => {
    let live = true;
    desk.port.call("history", { sid, before }).then(items => {
      if (live) {
        set(current => [...items, ...current]);
        again(items.length === 50);
      }
    }).catch(e => { if (live) fail(issue(e)); });
    return () => { live = false; };
  }, [desk, sid, before]);
  return <Modal title={t.context} close={close}>
    {error && <ErrorBox error={error} />}
    {!error && rows.length === 0 && <p>{t.noContext}</p>}
    {more && <button className="secondary" onClick={() => earlier(rows[0].id)}>{t.earlier}</button>}
    {rows.map(row => <div key={row.id} className="history-row">
      <small>{row.role === "user" ? t.user : t.assistant}</small>
      <pre dir="auto" className="plain">{row.content}</pre>
    </div>)}
  </Modal>;
}

function Rename({ close }: Close) {
  const { t, title } = useLocale();
  const desk = useDesktop();
  const { jobs, busy } = useStateView();
  const [name, change] = useState(title(desk.session));
  return <Modal title={t.rename} close={close}>
    <form onSubmit={async e => {
      e.preventDefault();
      if (await desk.update({ title: name.trim() })) close();
    }}>
      <label>{t.title}<input value={name} maxLength={160} onChange={e => change(e.target.value)} /></label>
      <footer>
        <button type="button" className="secondary" onClick={close}>{t.cancel}</button>
        <button className="primary" disabled={!name.trim() || busy || jobs.some(active)}>{t.save}</button>
      </footer>
    </form>
  </Modal>;
}

export interface Options {
  motion: boolean;
  setMotion: (enabled: boolean) => void;
  setLanguage: (language: Language) => void;
}

function Preferences({ close, motion, setMotion, setLanguage }: Close & Options) {
  const desk = useDesktop();
  const { t, language } = useLocale();
  const { port, version, managed, phase, busy, open, error } = useStateView();
  return <Modal title={t.settings} close={close}>
    <div className="preference">
      <span>{t.language}</span>
      <div className="segments" role="group" aria-label={t.language}>
        {(["ru", "en"] as const).map(lang => <button key={lang} lang={lang} aria-pressed={language === lang}
          onClick={() => setLanguage(lang)}>{languages[lang]}</button>)}
      </div>
    </div>
    <div className="preference">
      <label>{t.motion}<input type="checkbox" role="switch" checked={motion} onChange={e => setMotion(e.target.checked)} /></label>
    </div>
    <p className="reduced-note">{t.reduced}</p>
    <div className="preference"><strong>{t.server}</strong><span className="status"><Dot state={phase}/>{t.phase[phase]}</span></div>
    {port > 0 && <p>127.0.0.1:{port} · {t.version} {version}<br/>{managed ? t.managed : t.external}</p>}
    {error && <ErrorBox error={error} dismiss={() => desk.report()} />}
    {phase === "ready" && <p>{managed ? t.stopHint : t.externalHint}</p>}
    <footer>
      {managed && phase === "ready" && <button className="secondary" disabled={busy || open.some(active)}
        onClick={() => void desk.stop()}>{t.stopServer}</button>}
      {phase !== "ready" && phase !== "loading" && <button className="secondary"
        onClick={() => void desk.connect()}>{t.startServer}</button>}
      <button className="primary" onClick={close}>{t.done}</button>
    </footer>
  </Modal>;
}

export function Dialog({ page, ...props }: { page: Page } & Close & Options) {
  switch (page) {
    case "projects": return <Projects {...props} />;
    case "tasks": return <Tasks {...props} />;
    case "history": return <HistoryView {...props} />;
    case "rename": return <Rename {...props} />;
    case "settings": return <Preferences {...props} />;
    default: return <Models page={page} {...props} />;
  }
}

export function ContextButton({ open }: { open: Open }) {
  const { t } = useLocale();
  return <IconButton label={t.context} onClick={() => open("history")}><History /></IconButton>;
}
