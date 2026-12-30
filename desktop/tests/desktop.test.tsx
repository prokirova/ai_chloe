import { act, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { App } from "../src/App";
import { locale } from "../src/i18n";
import { event, fixture, job } from "./fixture";

const button = (name: string) => screen.getByRole("button", { name });
const approval = {
  id: "a123", expires: Date.now() / 1000 + 1000, kind: "cloud" as const,
  host: "provider.invalid", question: "Original request\nДанные/файл.csv",
};

describe("Desktop", () => {
  it("cancels the native chooser without granting a folder, then opens the selection in Plan", async () => {
    const user = userEvent.setup();
    const { desk, call, state } = fixture();
    render(<App desk={desk} />);
    await screen.findByText("Чем могу помочь?");
    await user.click(button("Проекты"));
    expect(screen.queryByText(/desktop\.json|python -m chloe/)).toBeNull();
    await user.click(button("Выбрать папку…"));
    expect(call).toHaveBeenCalledWith("pickProject");
    expect(call.mock.calls.some(([op]) => op === "create")).toBe(false);
    expect(desk.snapshot().projects).toEqual([]);
    state.folder = "/tmp/Новый проект";
    await user.click(button("Выбрать папку…"));
    await waitFor(() => expect(desk.session?.project).toEqual(state.folder));
    expect(call).toHaveBeenCalledWith("create", {
      project: state.folder, title: "Новый проект", mode: "plan", model: "llama",
    });
    expect(screen.getByRole("combobox", { name: "Режим проекта" })).toHaveValue("plan");
    expect(screen.queryByRole("dialog")).toBeNull();
    await user.click(button("Проекты"));
    expect(within(screen.getByRole("dialog")).getByText(state.folder)).toBeVisible();
  });

  it("respects a server with a fixed set of projects", async () => {
    const user = userEvent.setup();
    const { desk, call, connection } = fixture();
    connection.canPickProject = false;
    connection.projects = ["/tmp/shop"];
    render(<App desk={desk} />);
    await screen.findByText("Чем могу помочь?");
    await user.click(button("Проекты"));
    expect(screen.queryByText("Выбрать папку…")).toBeNull();
    expect(screen.getByText("/tmp/shop")).toBeVisible();
    expect(await desk.pickProject()).toBe(false);
    expect(call.mock.calls.some(([op]) => op === "pickProject")).toBe(false);
  });

  it("starts in Russian and persists a live language and motion change", async () => {
    const user = userEvent.setup();
    const view = render(<App desk={fixture().desk} />);
    expect(await screen.findByText("Чем могу помочь?")).toBeVisible();
    expect(document.documentElement).toHaveAttribute("lang", "ru");
    expect(document.querySelector(".activity")).toBeNull();
    await user.click(button("Настройки"));
    await user.click(button("English"));
    expect(screen.getByRole("dialog", { name: "Settings" })).toBeVisible();
    await user.click(screen.getByRole("switch"));
    await user.click(button("Done"));
    view.unmount();
    render(<App desk={fixture().desk} />);
    expect(await screen.findByText("What can I do for you?")).toBeVisible();
    expect(document.documentElement.lang).toBe("en");
    expect(document.querySelector(".shell")).toHaveClass("no-motion");
  });

  it("keeps an unavailable local model selected and never sends on a Cloud switch", async () => {
    const { desk, call } = fixture();
    const user = userEvent.setup();
    render(<App desk={desk} />);
    expect(await screen.findByText(/· Недоступна/)).toBeVisible();
    expect(button("Локально")).toHaveAttribute("aria-pressed", "true");
    expect(call.mock.calls.map(([op]) => op)).not.toContain("update");
    await user.click(button("Облако"));
    await user.click(within(screen.getByRole("dialog")).getByText("zai"));
    expect(await screen.findByText(/· Не проверена/)).toBeVisible();
    expect(button("Облако")).toHaveAttribute("aria-pressed", "true");
    expect(call.mock.calls.map(([op]) => op)).not.toContain("submit");
  });

  it.each([true, false])("binds a consent decision to its exact id (%s)", async allow => {
    const item = job({ status: "waiting_approval", approval });
    const { desk, call } = fixture([item]);
    const user = userEvent.setup();
    render(<App desk={desk} />);
    expect(await screen.findByText("provider.invalid")).toBeVisible();
    expect(screen.getByText(/Данные\/файл.csv/)).toBeInTheDocument();
    expect(document.querySelector(".satellite.working")).toBeNull();
    await user.click(button(allow ? "Разрешить для этой задачи" : "Отклонить"));
    expect(call).toHaveBeenCalledWith("approval", { jid: item.id, allow, approval_id: approval.id });
    expect(call.mock.calls.filter(([op]) => op === "approval")).toHaveLength(1);
    expect(screen.queryByText("provider.invalid")).not.toBeInTheDocument();
  });

  it("keeps the approval visible when the activity panel would cover the chat", async () => {
    const media = Object.assign(new EventTarget(), { matches: false });
    vi.mocked(window.matchMedia).mockReturnValueOnce(media as MediaQueryList);
    const { desk, call } = fixture([job({ status: "waiting_approval", approval })]);
    const user = userEvent.setup();
    render(<App desk={desk} />);
    expect(await screen.findByRole("button", { name: "Свернуть панель" })).toBeVisible();
    act(() => {
      media.matches = true;
      media.dispatchEvent(new Event("change"));
    });
    expect(document.querySelector(".activity")).toBeNull();
    await user.click(button("Открыть панель действий"));
    await user.click(button("Свернуть панель"));
    await user.click(button("Отклонить"));
    expect(call).toHaveBeenCalledWith("approval", expect.objectContaining({ allow: false }));
    expect(document.querySelector(".activity")).toBeNull();
  });

  it("disables the buttons of an expired request", async () => {
    const { desk } = fixture([job({ status: "waiting_approval", approval: { ...approval, expires: 1 } })]);
    render(<App desk={desk} />);
    expect(await screen.findByText("Время подтверждения истекло")).toBeVisible();
    expect(button("Разрешить для этой задачи")).toBeDisabled();
    expect(button("Отклонить")).toBeDisabled();
  });

  it("replaces provisional text on cancellation, leaving any evidence accessible", async () => {
    const { desk, state, emit } = fixture([job({ preview: "Черновой текст" })]);
    render(<App desk={desk} />);
    expect(await screen.findByText("Черновой текст")).toBeVisible();
    expect(document.querySelector(".satellite.working")).toBeVisible();
    state.jobs[0] = job({ status: "cancelled" });
    act(() => {
      emit({ ...event(1, "tool.finished", { ok: true, name: "read_code" }),
        output: { output: "CODE = 42", path: "тест.py", truncated: 0 } });
      emit(event(2, "job.cancelled"));
    });
    expect(await screen.findByText("Частичный результат")).toBeVisible();
    expect(screen.queryByText("Черновой текст")).not.toBeInTheDocument();
    expect(screen.getByText("CODE = 42")).toBeInTheDocument();
    expect(document.querySelector(".satellite.working")).toBeNull();
    expect(screen.queryByText("Выполнено")).toBeNull();
  });

  it("does not label a denied tool call as a partial result", async () => {
    const { desk, state, emit } = fixture([job({ preview: "Черновой текст" })]);
    render(<App desk={desk} />);
    expect(await screen.findByText("Черновой текст")).toBeVisible();
    state.jobs[0] = job({ status: "failed", result: "Запрос отменён." });
    act(() => {
      emit({ ...event(1, "tool.finished", { ok: false, name: "web_search" }),
        output: { output: "User declined.", truncated: 0 } });
      emit(event(2, "job.failed"));
    });
    expect(await screen.findByText("Запрос отменён.")).toBeVisible();
    expect(screen.queryByText("Частичный результат")).toBeNull();
  });

  it("renders tables, a literal diff and safe web links without loading external images", async () => {
    const { desk, open } = fixture([
      job({ id: "1", status: "succeeded", result: '{"columns":["Заказы"],"rows":[[5]]}' }),
      job({ id: "2", status: "succeeded", text: "/diff", result: "-bad\n+good" }),
      job({ id: "3", status: "succeeded", result: "![art](https://example.org/img) [docs](https://example.org/) [bad](file:///x)" }),
    ]);
    const user = userEvent.setup();
    render(<App desk={desk} />);
    expect(await screen.findByRole("columnheader", { name: "Заказы" })).toBeVisible();
    expect(document.querySelector(".added")).toHaveTextContent("+good");
    expect(document.querySelector("img[src^=http]")).toBeNull();
    expect(document.querySelector("a[href]")).toBeNull();
    await user.click(button("docs"));
    const dialog = screen.getByRole("dialog", { name: "Открыть в браузере?" });
    expect(dialog.closest(".markdown")).toBeNull();
    expect(dialog).toHaveTextContent("https://example.org/");
    await user.click(within(dialog).getByRole("button", { name: "Отменить" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(open).not.toHaveBeenCalled();
    await user.click(button("docs"));
    await user.click(button("Открыть"));
    await waitFor(() => expect(open).toHaveBeenCalledWith("https://example.org/"));
    expect(open).toHaveBeenCalledTimes(1);
  });

  it("formats dates, numbers and plural categories by UI language", () => {
    const ru = locale("ru"), en = locale("en");
    expect([1, 2, 11, 21].map(n => ru.count(n, ru.t.numberOfFiles))).toEqual(["1 файл", "2 файла", "11 файлов", "21 файл"]);
    expect(en.count(2, en.t.numberOfTasks)).toBe("2 active tasks");
    expect(ru.number(12.5)).toBe("12,5");
    expect(en.date(1700000000)).not.toEqual(ru.date(1700000000));
  });
});
