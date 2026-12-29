import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

vi.stubGlobal("ResizeObserver", class {
  observe() {}
  disconnect() {}
});
window.matchMedia ??= vi.fn().mockReturnValue({ matches: false });
HTMLElement.prototype.scrollIntoView ??= vi.fn();
HTMLDialogElement.prototype.showModal ??= function () { this.open = true; };
HTMLDialogElement.prototype.close ??= function () { this.open = false; };

afterEach(() => {
  cleanup();
  localStorage.clear();
  document.documentElement.lang = "";
  vi.useRealTimers();
});
