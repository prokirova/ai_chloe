import {
  createContext, useContext, useEffect, useId, useRef, useState, useSyncExternalStore,
  type ButtonHTMLAttributes, type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import { AlertCircle, Check, Copy, ExternalLink, X } from "lucide-react";
import { type Issue, type ModelState, type Status } from "./api";
import { Desktop } from "./controller";
import { useLocale } from "./i18n";
import satellite from "./orbit.svg";

export const DeskContext = createContext<Desktop | null>(null);
export function useDesktop() {
  const desk = useContext(DeskContext);
  if (!desk) throw Error("Chloe");
  return desk;
}

export function useStateView() {
  const desk = useDesktop();
  return useSyncExternalStore(desk.subscribe, desk.snapshot);
}

export function Satellite({ working = false, glow = false }: { working?: boolean; glow?: boolean }) {
  return <span aria-hidden className={"satellite" + (working ? " working" : glow ? " idle" : "")}>
    <img alt="" src={satellite} draggable={false} />
  </span>;
}

type IconProps = ButtonHTMLAttributes<HTMLButtonElement> & { label: string };
export function IconButton({ label, className, ...props }: IconProps) {
  return <button type="button" title={label} aria-label={label} className={"icon-button " + (className || "")} {...props} />;
}

export function Modal({ title, close, children, wide }: {
  title: string; close: () => void; children: ReactNode; wide?: boolean;
}) {
  const { t } = useLocale();
  const id = useId();
  const ref = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);
  return <dialog ref={ref} className={wide ? "modal wide" : "modal"} aria-labelledby={id}
    onCancel={e => { e.preventDefault(); close(); }}
    onClick={e => { if (e.target === ref.current) close(); }}>
    <div className="modal-inner">
      <header><h2 id={id}>{title}</h2><IconButton label={t.close} onClick={close}><X /></IconButton></header>
      <div className="modal-content">{children}</div>
    </div>
  </dialog>;
}

export function ErrorBox({ error, dismiss, children }: { error: Issue; dismiss?: () => void; children?: ReactNode }) {
  const { t } = useLocale();
  const message = t.errors[error.code as keyof typeof t.errors] || t.errors.unknown;
  return <div role="alert" className="error-box">
    <AlertCircle />
    <div>{message}
      {error.detail && <details><summary>{t.details}</summary><pre>{error.detail}</pre></details>}
      {children}
    </div>
    {dismiss && <IconButton label={t.close} onClick={dismiss}><X /></IconButton>}
  </div>;
}

export function Dot({ state }: { state: Status | ModelState | string }) {
  return <i aria-hidden className={"dot " + state} />;
}

export function CopyButton({ text }: { text: string }) {
  const { t } = useLocale();
  const desk = useDesktop();
  const [copied, set] = useState(false);
  useEffect(() => {
    if (copied) {
      const id = window.setTimeout(() => set(false), 1600);
      return () => window.clearTimeout(id);
    }
  }, [copied]);
  return <IconButton label={copied ? t.copied : t.copy} onClick={async () => {
    try { await navigator.clipboard.writeText(text); set(true); }
    catch { desk.report({ code: "clipboard" }); }
  }}>{copied ? <Check /> : <Copy />}</IconButton>;
}

export function Link({ url, children }: { url?: string; children: ReactNode }) {
  const desk = useDesktop();
  const { t } = useLocale();
  const [host, setHost] = useState<Element | null>(null);
  if (!url || !/^https?:\/\//i.test(url)) return <span>{children}</span>;
  const close = () => setHost(null);
  return <>
    <button className="inline-link" title={url} aria-haspopup="dialog"
      onClick={e => setHost(e.currentTarget.closest(".shell") ?? document.body)}>{children}<ExternalLink /></button>
    {host && createPortal(<Modal title={t.externalLink} close={close}>
      <p>{t.linkNotice}</p><pre dir="ltr">{url}</pre>
      <footer>
        <button className="secondary" onClick={close}>{t.cancel}</button>
        <button className="primary" onClick={async () => {
          try { await desk.port.open(url); } catch (error) { desk.report(error); }
          close();
        }}>{t.visit}</button>
      </footer>
    </Modal>, host)}
  </>;
}
