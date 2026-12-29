import { useEffect, useState } from "react";
import {
  ArrowUp, ChevronLeft, ChevronRight, Files, FileText, FlaskConical, Folder, GitCompare,
  Paperclip, RefreshCw, Terminal,
} from "lucide-react";
import { active, issue, leaf, type Attachment, type FileView, type Issue, type Mode } from "./api";
import { useLocale } from "./i18n";
import { CopyButton, ErrorBox, IconButton, Modal, useDesktop, useStateView } from "./shared";
import { Diff, Table } from "./Results";

type Dialog = "files" | "commands" | "tests";

export function ProjectBar({ showFiles }: { showFiles: () => void }) {
  const { t } = useLocale();
  const desk = useDesktop();
  const { jobs, busy, phase } = useStateView();
  const [dialog, set] = useState<Dialog>();
  const session = desk.session!;
  const blocked = busy || jobs.some(active) || phase !== "ready";
  const tests = ["build", "debug"].includes(session.mode);
  return <>
    <div className="project-bar">
      <label className="mode-picker" title={t.modeHint[session.mode]}>
        <select aria-label={t.projectMode} disabled={blocked} value={session.mode}
          onChange={e => void desk.update({ mode: e.target.value as Mode })}>
          {(["plan", "build", "debug", "review"] as const).map(mode =>
            <option key={mode} value={mode}>{t.mode[mode]}</option>)}
        </select>
      </label>
      <button title={session.project!} onClick={showFiles}><Files />{t.files}</button>
      <button disabled={blocked} onClick={() => void desk.submit("/diff")}><GitCompare />{t.changes}</button>
      <button disabled={blocked || !tests} title={tests ? t.runTests : t.readOnlyHint}
        onClick={() => set("tests")}><FlaskConical />{t.tests}</button>
      <button disabled={blocked || session.mode !== "build"} title={t.processHint}
        onClick={() => set("commands")}><Terminal />{t.commands}</button>
    </div>
    {dialog && <Commands tests={dialog === "tests"} close={() => set(undefined)} />}
  </>;
}

function Commands({ tests, close }: { tests: boolean; close: () => void }) {
  const { t } = useLocale();
  const desk = useDesktop();
  const { busy } = useStateView();
  const [name, setName] = useState("");
  const [value, setValue] = useState("");
  const valid = /^[A-Za-z0-9_-]{1,48}$/.test(name);
  const send = async (text: string) => {
    if (await desk.submit(text)) close();
  };
  return <Modal title={tests ? t.runTests : t.commands} close={close}>
    <p>{tests ? t.testHint : t.processHint}</p>
    <div className="path">{desk.session?.project}</div>
    {!tests && <label>{t.processName}
      <input value={name} placeholder="app" maxLength={48} onChange={e => setName(e.target.value)} />
    </label>}
    <label>{tests ? t.testCommand : t.command}
      <input placeholder={tests ? t.testAuto : undefined} value={value} onChange={e => setValue(e.target.value)} />
    </label>
    {!tests && <div className="controls">
      <button className="secondary compact" disabled={busy} onClick={() => void send("/terminals")}>{t.processes}</button>
      <button className="secondary compact" disabled={busy || !valid} onClick={() => void send("/output " + name)}>{t.output}</button>
      <button className="secondary compact" disabled={busy || !valid} onClick={() => void send("/stop " + name)}>{t.stop}</button>
    </div>}
    <footer>
      <button className="secondary" onClick={close}>{t.cancel}</button>
      <button className="primary" disabled={busy || (!tests && (!valid || !value.trim()))}
        onClick={() => void send(tests ? ("/test " + value).trimEnd() : "/start " + name + " " + value)}>
        {tests ? t.runTests : t.start}
      </button>
    </footer>
  </Modal>;
}

function relative(root: string, path: string) {
  const clean = path.replaceAll("\\", "/");
  const prefix = root.replaceAll("\\", "/") + "/";
  return clean.startsWith(prefix) ? clean.slice(prefix.length) : clean;
}

function parent(path: string) {
  return path.split("/").slice(0, -1).join("/");
}

interface FileProps {
  initialPath: string;
  attachments: Attachment[];
  add: (attachment: Attachment) => void;
  close: () => void;
}

export function FileBrowser({ initialPath, attachments, add, close }: FileProps) {
  const { t, count } = useLocale();
  const desk = useDesktop();
  const { sid, phase, busy, jobs } = useStateView();
  const [path, setPath] = useState("");
  const [offset, setOffset] = useState(0);
  const [folder, setFolder] = useState<FileView>();
  const [selected, select] = useState(initialPath);
  const [file, show] = useState<FileView>();
  const [error, problem] = useState<Issue>();
  const [version, refresh] = useState(0);
  const [loading, wait] = useState(false);
  const [reading, read] = useState(false);
  function navigate(path: string) {
    select(""); setOffset(0); setPath(path);
  }

  useEffect(() => {
    let live = true;
    wait(true); problem(undefined);
    desk.port.call("files", { sid, path, offset }).then(value => {
      if (live) setFolder(value);
    }).catch(e => { if (live) problem(issue(e)); }).finally(() => { if (live) wait(false); });
    return () => { live = false; };
  }, [desk, sid, offset, path, version]);

  useEffect(() => {
    let live = true;
    show(undefined);
    if (!selected || !folder) return;
    read(true); problem(undefined);
    desk.port.call("files", { sid, path: relative(folder.root, selected) }).then(value => {
      if (live) {
        if (value.entries) navigate(value.path === "." ? "" : value.path);
        else show(value);
      }
    }).catch(e => { if (live) problem(issue(e)); }).finally(() => { if (live) read(false); });
    return () => { live = false; };
  }, [desk, sid, selected, folder]);

  const attached = attachments.some(a => a.path === file?.path && a.revision === file.revision);
  const patch = file && /\.(diff|patch)$/i.test(file.path);
  return <Modal wide title={desk.session?.project ? t.fileTree : t.workFolder} close={close}>
    <div className="strip">
      <div className="path">{folder?.root}{path && " / " + path}</div>
      <IconButton label={t.refresh} onClick={() => refresh(version + 1)}><RefreshCw /></IconButton>
    </div>
    <p className="muted">{t.attachHint}</p>
    {error && <ErrorBox error={error} />}
    <div className="browser">
      <div className="tree">
        <div className="tree-head">
          <IconButton disabled={!path} label={t.folderUp} onClick={() => navigate(parent(path))}><ArrowUp /></IconButton>
          {loading ? t.state.loading : count(folder?.total || 0, t.numberOfFiles)}
        </div>
        <div className="nodes" aria-label={t.files}>
          {folder?.entries?.map(entry => <button key={entry.path} disabled={loading}
            title={entry.path} aria-pressed={file?.path === entry.path}
            onClick={() => entry.directory ? navigate(entry.path) : select(entry.path)}>
            {entry.directory ? <Folder /> : <FileText />} <span>{entry.name}</span>
          </button>)}
          {folder?.total === 0 && <p>{t.empty}</p>}
        </div>
        {(offset > 0 || (folder?.total ?? 0) > 200) && <div className="controls">
          <IconButton disabled={!offset} label={t.previous} onClick={() => setOffset(offset - 200)}><ChevronLeft /></IconButton>
          <IconButton disabled={offset + 200 >= (folder?.total ?? 0)} label={t.next}
            onClick={() => setOffset(offset + 200)}><ChevronRight /></IconButton>
        </div>}
      </div>
      <div className="preview">
        {file ? <>
          <div className="strip"><strong title={file.path}>{leaf(file.path)}</strong><CopyButton text={file.content!} /></div>
          <div className="path">{file.path}</div>
          {file.kind === "table" ? <Table text={file.content!} /> : patch ? <Diff text={file.content!} /> :
            <pre dir="auto">{file.content}</pre>}
        </> : <div className="empty-preview"><FileText />{reading ? t.state.loading : t.preview}</div>}
      </div>
    </div>
    <footer>
      {patch && desk.session?.mode === "build" && <button className="secondary"
        disabled={busy || jobs.some(active)} title={t.patchHint}
        onClick={async () => { if (await desk.submit('/patch "' + file.path + '"')) close(); }}>{t.reviewPatch}</button>}
      {attachments.length >= 5 && !attached && <small>{t.attachLimit}</small>}
      <button className="primary" disabled={phase !== "ready" || !file?.revision || attached || attachments.length >= 5}
        onClick={() => { if (file?.revision) { add({ path: file.path, revision: file.revision }); close(); } }}>
        <Paperclip />{attached ? t.attached : t.add}
      </button>
    </footer>
  </Modal>;
}
