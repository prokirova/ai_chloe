import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Desktop, merge, saved, save } from "../src/controller";
import { event, fixture, job, sid } from "./fixture";

const tick = () => vi.advanceTimersByTimeAsync(80);

describe("SQLite reconciliation and SSE", () => {
  let desk: Desktop;

  beforeEach(() => { vi.useFakeTimers(); });
  afterEach(() => { desk?.dispose(); });

  it("does not automatically overlay a narrow project window on submit or reconnect", async () => {
    vi.mocked(window.matchMedia).mockReturnValueOnce(Object.assign(new EventTarget(), { matches: true }) as MediaQueryList);
    const test = fixture();
    test.connection.sessions[0].project = "/tmp/shop";
    desk = test.desk;
    await desk.connect();
    await desk.submit("/test");
    await tick();
    expect(desk.snapshot().activity).toBe(false);
    await desk.connect(false);
    await tick();
    expect(desk.snapshot().focus).toBe(job().id);
    expect(desk.snapshot().activity).toBe(false);
    desk.toggle();
    expect(desk.snapshot().activity).toBe(true);
  });

  it("restores the last committed event after an interrupted refresh without re-posting a job", async () => {
    const test = fixture();
    desk = test.desk;
    await desk.connect();
    await desk.submit("Текст");
    const { state, emit, call } = test;
    const old = state.sub;
    const first = event(10, "model.started");
    emit(first);
    state.onStream({ subscription: old, event: first });
    await tick();
    expect(saved("cursor." + sid)).toBe("10");
    expect(desk.snapshot().events).toHaveLength(1);
    emit(event(11, "model.progress"));
    state.onStream({ subscription: old, error: "disconnected" });
    state.jobs[0] = job({ result: "Готово", status: "succeeded" });
    expect(desk.snapshot().phase).toBe("offline");
    await vi.advanceTimersByTimeAsync(710);
    expect(desk.snapshot().phase).toBe("ready");
    expect(state.sub).not.toBe(old);
    expect(call).toHaveBeenCalledWith("watch", { sid, subscription: state.sub, after: 10 });
    state.onStream({ subscription: old, event: event(99, "job.failed") });
    state.onStream({ subscription: state.sub, event: state.events[1] });
    emit(event(12, "job.succeeded"));
    await tick();
    expect(saved("cursor." + sid)).toBe("12");
    expect(saved("job." + sid)).toBe(job().id);
    expect(desk.snapshot().jobs.map(j => j.result)).toEqual(["Готово"]);
    expect(desk.snapshot().events.map(e => e.id)).toEqual([10, 11, 12]);
    expect(call.mock.calls.filter(([op]) => op === "submit")).toHaveLength(1);
  });

  it("distinguishes an old reply from a live call with separate start and finish events", async () => {
    const test = fixture([job()]);
    test.connection.sessions[0].model = "zai";
    desk = test.desk;
    await desk.connect();
    test.emit({ ...event(5, "model.finished", { ok: true }), time: 1234 });
    await tick();
    expect(desk.snapshot().profile?.state).toBe("unverified");
    test.emit(event(6, "model.started"));
    await tick();
    test.emit(event(7, "model.finished", { ok: true }));
    await tick();
    expect(desk.snapshot().profile?.state).toBe("ready");
    test.emit(event(8, "model.started"));
    test.emit(event(9, "model.finished", { ok: false }));
    await tick();
    expect(desk.snapshot().profile?.state).toBe("error");
  });

  it("restores a job outside the newest page and loads the gap without duplicates", async () => {
    const jobs = Array.from({ length: 117 }, (_, i) =>
      job({ id: String(i).padStart(32, "0"), created: 100 + i, status: "succeeded" }));
    save("job." + sid, jobs[2].id);
    desk = fixture(jobs).desk;
    await desk.connect();
    expect(desk.snapshot().focus).toBe(jobs[2].id);
    expect(desk.snapshot().jobs).toHaveLength(51);
    await desk.earlier();
    await desk.earlier();
    expect(desk.snapshot().jobs).toEqual(jobs);
    expect(desk.snapshot().older).toBe(false);
  });

  it("does not allow an older snapshot to overwrite a terminal update", () => {
    const complete = job({ status: "succeeded", updated: 20 });
    expect(merge([complete], [job({ updated: 19 })])).toEqual([complete]);
  });

  it("keeps a conflict visible after re-reading a changed approval", async () => {
    const item = job({ status: "waiting_approval", approval: { id: "one", expires: 5000, question: "Approve?" } });
    const test = fixture([item]);
    desk = test.desk;
    await desk.connect();
    await tick();
    test.state.jobs[0] = job({ status: "cancelled" });
    test.call.mockRejectedValueOnce({ code: "http409", detail: "Expired" });
    expect(await desk.control(item, "approval", true)).toBe(false);
    expect(desk.snapshot().jobs[0].status).toBe("cancelled");
    expect(desk.snapshot().error).toEqual({ code: "http409", detail: "Expired" });
    expect(test.call.mock.calls.filter(([op]) => op === "approval")).toHaveLength(1);
  });

  it("retains the request id across explicit retry after a lost submit response", async () => {
    const test = fixture();
    test.connection.sessions[0].title = "История";
    desk = test.desk;
    await desk.connect();
    test.call.mockRejectedValueOnce({ code: "timeout" });
    expect(await desk.submit("One")).toBe(false);
    await vi.advanceTimersByTimeAsync(710);
    expect(test.call.mock.calls.filter(([op]) => op === "submit")).toHaveLength(1);
    expect(await desk.submit("One")).toBe(true);
    const attempts = test.call.mock.calls.filter(([op]) => op === "submit");
    expect(attempts[0][1]).toEqual(attempts[1][1]);
  });

  it.each(["One", "Edited"])("reconciles a lost submit response without clearing a newer draft (%s)", async draft => {
    const test = fixture();
    test.connection.sessions[0].title = "История";
    desk = test.desk;
    await desk.connect();
    test.call.mockImplementationOnce(async (_op, data) => {
      test.state.jobs.push(job({ text: "One", request_id: String(data?.request_id) }));
      throw { code: "disconnected" };
    });
    expect(await desk.submit("One")).toBe(false);
    await vi.advanceTimersByTimeAsync(710);
    expect(desk.submittedDraft(draft, [])).toBe(draft === "One");
    expect(desk.submittedDraft("One", [])).toBe(false);
    expect(desk.snapshot().jobs).toHaveLength(1);
    expect(test.call.mock.calls.filter(([op]) => op === "submit")).toHaveLength(1);
  });
});
