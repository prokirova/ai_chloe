import { memo, type ReactNode } from "react";
import Markdown from "react-markdown";
import gfm from "remark-gfm";
import { FileText } from "lucide-react";
import { leaf, type JournalEvent, type Job } from "./api";
import { useLocale } from "./i18n";
import { CopyButton, Link } from "./shared";

export function Diff({ text }: { text: string }) {
  // A large generated patch can have hundreds of thousands of short lines.
  // Preserve the complete content without creating a DOM node per line.
  if (text.length > 200000 || text.split("\n", 5001).length > 5000)
    return <pre className="diff" dir="ltr">{text}</pre>;
  const lines = text.split("\n");
  return <pre className="diff" dir="ltr">{lines.map((line, i) =>
    <span key={i} className={line.startsWith("+") ? "added" : line.startsWith("-") ? "removed" :
      line.startsWith("@@") ? "hunk" : ""}>{line}{i < lines.length - 1 ? "\n" : ""}</span>)}</pre>;
}

export function Table({ text, fallback }: { text: string; fallback?: ReactNode }) {
  const { t, number } = useLocale();
  try {
    const value = JSON.parse(text);
    if (Array.isArray(value.columns) && Array.isArray(value.rows) && value.rows.every(Array.isArray)) {
      return <div className="data">
        {value.file && <strong>{String(value.file)}</strong>}
        <div className="table-scroll">
          <table>
            <thead><tr>{value.columns.map((column: unknown, i: number) =>
              <th key={i} scope="col">{String(column ?? "")}</th>)}</tr></thead>
            <tbody>{value.rows.map((row: unknown[], i: number) => <tr key={i}>
              {row.map((cell, j) => <td key={j}>{String(cell ?? "")}</td>)}
            </tr>)}</tbody>
          </table>
        </div>
        {value.total_rows > value.rows.length && <p className="muted">
          {t.previewTable} {number(value.rows.length)} / {number(value.total_rows)}
        </p>}
      </div>;
    }
  } catch { /* Plain text or an explicitly truncated tool response. */ }
  return fallback ?? <pre>{text}</pre>;
}

const Reply = memo(function Reply({ text }: { text: string }) {
  return <div className="markdown">
    <Markdown remarkPlugins={[gfm]} components={{
      a: ({ href, children }) => <Link url={href}>{children}</Link>,
      img: ({ alt }) => <span>{alt}</span>,
      table: ({ children }) => <div className="table-scroll"><table>{children}</table></div>,
      input: ({ checked }) => <input type="checkbox" checked={checked} disabled readOnly />,
    }}>{text}</Markdown>
  </div>;
});

export function Result({ job }: { job: Job }) {
  const { t } = useLocale();
  const text = job.result || "";
  if (!text) return null;
  const command = job.text?.trim().split(/\s+/, 1)[0] || "";
  if (command === "/diff" || command === "/staged") return <Diff text={text} />;
  if (command.startsWith("/") && !["/plan", "/review", "/build", "/debug"].includes(command)) {
    return <div className="command-result">
      {["/start", "/send", "/stop", "/output", "/test", "/terminals"].includes(command) &&
        <div className="eyebrow">{t.outputs}</div>}
      <pre dir="auto">{text}</pre>
    </div>;
  }
  if (job.status !== "succeeded") return <pre className="plain" dir="auto">{text}</pre>;
  const reply = <Reply text={text} />;
  return text.trimStart().startsWith("{") ? <Table text={text} fallback={reply} /> : reply;
}

export function Evidence({ events, onFile }: { events: JournalEvent[]; onFile: (path: string) => void }) {
  const { t } = useLocale();
  const rows = events.filter(row => row.output);
  if (!rows.length) return null;
  return <details className="evidence">
    <summary>{t.evidence}</summary>
    {rows.map(row => <div key={row.id} className="evidence-row">
      <div className="strip">
        <code>{row.data.name || t.tests}</code>
        {row.output?.path && <button className="file-chip" title={row.output.path}
          onClick={() => onFile(row.output!.path!)}>
          <FileText /> <span>{leaf(row.output.path)}</span>
        </button>}
        <CopyButton text={row.output!.output} />
      </div>
      {row.output?.path && <div className="path">{row.output.path}</div>}
      <Table text={row.output!.output} />
      {!!row.output?.truncated && <small>{t.truncated}</small>}
    </div>)}
  </details>;
}
