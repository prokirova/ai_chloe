import { useEffect, useRef, useState } from "react";
import { Check, ChevronRight, CircleAlert, Cloud, LockKeyhole, Pause, Play, Square, X } from "lucide-react";
import { active, resumable, type Job, type JournalEvent, type Status } from "./api";
import { useLocale } from "./i18n";
import { CopyButton, Dot, IconButton, useDesktop, useStateView } from "./shared";
import { Diff, Table } from "./Results";

export function StatusLabel({ status }: { status: Status }) {
  const { t } = useLocale();
  return <span className={"status " + status}><Dot state={status} />{t.status[status]}</span>;
}

export function Controls({ job }: { job: Job }) {
  const desk = useDesktop();
  const { phase, busy } = useStateView();
  const { t } = useLocale();
  const pause = job.status === "queued" || (["running", "waiting_approval"].includes(job.status) && job.task_id !== null);
  const cancel = ["queued", "running", "waiting_approval", "paused"].includes(job.status);
  const resume = resumable(job);
  if (!pause && !cancel && !resume) return null;
  return <div className="controls">
    {pause && <button className="secondary compact" disabled={busy || phase !== "ready"}
      onClick={() => void desk.control(job, "pause")}><Pause />{t.pause}</button>}
    {resume && <button className="primary compact" disabled={busy || phase !== "ready"}
      onClick={() => void desk.control(job, "resume")}><Play />{t.resume}</button>}
    {cancel && <button className="secondary compact" disabled={busy || phase !== "ready"}
      onClick={() => void desk.control(job, "cancel")}><Square />{t.stopTask}</button>}
  </div>;
}

export function Permission({ job }: { job: Job }) {
  const { t, time } = useLocale();
  const desk = useDesktop();
  const { phase, busy } = useStateView();
  const approval = job.approval!;
  const [expired, mark] = useState(approval.expires * 1000 <= Date.now());
  useEffect(() => {
    const id = window.setTimeout(() => mark(true), Math.max(0, approval.expires * 1000 - Date.now()));
    return () => window.clearTimeout(id);
  }, [approval.expires]);
  const cloud = approval.kind === "cloud";
  const diff = approval.kind === "patch" || approval.kind === "restore";
  const command = approval.kind === "tests" || approval.kind === "command";
  const structured = cloud && approval.host || (diff || command) && approval.preview;
  const heading = { cloud: t.cloudApproval, patch: t.patchApproval, command: t.runApproval,
    restore: t.restoreApproval + " #" + approval.checkpoint + "?",
    action: t.approval, tests: t.testApproval }[approval.kind ?? "action"];
  const disabled = busy || expired || phase !== "ready";
  return <section className="permission card" aria-label={heading}>
    <h3>{cloud ? <Cloud /> : <LockKeyhole />}{heading}</h3>
    {cloud && <strong className="host">{approval.host}</strong>}
    <p>{cloud ? t.cloudNotice : command ? t.commandNotice : t.review}</p>
    {approval.paths?.map(path => <div key={path} dir="ltr" className="path">{path}</div>)}
    {diff ? <Diff text={approval.preview || approval.question} /> :
      (!cloud || !structured) && <pre className="question" dir="auto">{approval.preview || approval.question}</pre>}
    {structured && <details><summary>{t.original}</summary>
      <pre className="question" dir="auto">{approval.question}</pre>
    </details>}
    <div className="controls">
      <button className="primary" disabled={disabled} onClick={() => void desk.control(job, "approval", true)}>
        {cloud ? t.cloudAllow : t.allow}
      </button>
      <button className="secondary" disabled={disabled}
        onClick={() => void desk.control(job, "approval", false)}>{t.deny}</button>
    </div>
    <small>{expired ? t.expired : [t.expires, time(approval.expires)].join(" ")}</small>
  </section>;
}

function Step({ event, last, working }: { event: JournalEvent; last: boolean; working: boolean }) {
  const { t, time, number } = useLocale();
  const { data, type, output } = event;
  const status = type.startsWith("job.") ? type.slice(4) as Status : undefined;
  const label = type === "approval.decided" ? (data.allow ? t.permitted : t.denied) :
    status ? t.status[status] : t.steps[type as keyof typeof t.steps] || type;
  const bad = data.ok === false || status === "failed" || type === "approval.expired";
  const waiting = last && status === "waiting_approval";
  const pending = last && working && !waiting;
  const muted = data.allow === false || status === "cancelled" || type === "tool.skipped" || status === "interrupted";
  const completed = status === "succeeded" || data.ok === true || data.allow === true || type === "checkpoint.saved";
  const style = bad ? "bad" : waiting ? "await" : pending ? "progress" : muted ? "muted" : completed ? "ok" : "record";
  const body = <span className="step-title">{label}
    {data.name && <code>{data.name}</code>}
    {data.number != null && " #" + number(data.number)}
    {data.code != null && <small>{t.returnCode} {number(data.code)}</small>}
    {!data.name && bad && !status && <small>{t.stepError}</small>}
  </span>;
  return <li className={"step " + style}>
    <span className="marker">{bad ? <CircleAlert /> : muted ? <X /> : style === "ok" ? <Check /> : null}</span>
    <div className="step-content">
      {output ? <details>
        <summary>{body}</summary>
        {output.path && <div className="path">{output.path}</div>}
        <Table text={output.output} />{!!output.truncated && <small>{t.truncated}</small>}
        <CopyButton text={output.output} />
      </details> : body}
    </div>
    <time>{time(event.time)}</time>
  </li>;
}

function steps(events: JournalEvent[]) {
  // A finished operation replaces its start marker. Progress ticks are
  // rendered in the chat draft, so large replies never grow this list.
  return events.filter((event, i) => {
    if (event.type === "model.progress" || event.type === "turn.started") return false;
    if (event.type === "job.running" && !event.data.attempt) return false;
    if (event.type.endsWith(".started")) {
      const finish = event.type.replace(".started", ".finished");
      if (events.slice(i + 1).some(e => e.type === finish && e.data.name === event.data.name)) return false;
    }
    return true;
  });
}

export function Activity() {
  const { t, date } = useLocale();
  const desk = useDesktop();
  const { jobs, events, focus } = useStateView();
  const job = jobs.find(j => j.id === focus);
  const rows = steps(events);
  const scroll = useRef<HTMLOListElement>(null);
  useEffect(() => {
    const media = desk.activityOverlay;
    const collapse = () => {
      if (media.matches && desk.snapshot().activity) desk.toggle();
    };
    media.addEventListener("change", collapse);
    return () => media.removeEventListener("change", collapse);
  }, [desk]);
  useEffect(() => {
    const list = scroll.current;
    if (list && !list.querySelector("[open]")) list.scrollTop = list.scrollHeight;
  }, [rows.length, focus]);
  return <aside className="activity violet-edge" aria-label={t.activity}>
    <header><h2>{t.activity}</h2><IconButton label={t.collapse} onClick={() => desk.toggle()}><ChevronRight /></IconButton></header>
    {!job ? <p className="muted">{t.noActions}</p> : <>
      <div className="activity-title">
        <StatusLabel status={job.status} />
        <small>{date(job.created)}</small>
        <div className="job-id"><code>{job.id}</code><CopyButton text={job.id} /></div>
      </div>
      <ol className="timeline" ref={scroll}>
        {rows.map((e, i) => <Step key={e.id} event={e} last={i === rows.length - 1} working={active(job)} />)}
      </ol>
      <div className="activity-bottom">
        <Controls job={job} />
        {job.result && <button className="secondary full" onClick={() => {
          document.getElementById("job-" + job.id)?.scrollIntoView({ block: "center" });
          if (desk.activityOverlay.matches) desk.toggle();
        }}>{t.chooseTask}<ChevronRight /></button>}
      </div>
    </>}
  </aside>;
}
