/// <reference types="vitest/jsdom" />

import "@testing-library/jest-dom/vitest";
import { cleanup } from "@testing-library/react";
import { afterEach, vi } from "vitest";

// Node 26 exposes its own localStorage without a backing file. Use the test window's storage.
vi.stubGlobal("localStorage", jsdom.window.localStorage);
vi.stubGlobal("ResizeObserver", class {
  observe() {}
  disconnect() {}
});
window.matchMedia ??= vi.fn().mockImplementation(() => Object.assign(new EventTarget(), { matches: false }));
HTMLElement.prototype.scrollIntoView ??= vi.fn();
HTMLDialogElement.prototype.showModal ??= function () { this.open = true; };
HTMLDialogElement.prototype.close ??= function () { this.open = false; };

afterEach(() => {
  cleanup();
  localStorage.clear();
  document.documentElement.lang = "";
  vi.useRealTimers();
});
