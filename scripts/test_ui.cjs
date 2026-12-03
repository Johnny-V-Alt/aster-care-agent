/* Browser integration smoke test. Requires Playwright and an already running app.
   Usage: BASE_URL=http://127.0.0.1:8000 node scripts/test_ui.cjs
   It creates synthetic sessions, a ticket, and a disabled test knowledge item.
   Run against an isolated CARE_DATA_DIR when keeping a clean demo database matters. */
const fs = require("node:fs");
const path = require("node:path");
const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const { chromium } = require("playwright");
const base = process.env.BASE_URL || "http://127.0.0.1:8000";
const output = path.resolve(__dirname, "../reports/screenshots");
fs.mkdirSync(output, { recursive: true });
const checks = [];
const errors = [];

async function launch() {
  try { return await chromium.launch({ headless: true }); }
  catch (error) {
    if (process.platform === "win32") return chromium.launch({ headless: true, channel: "chrome" });
    throw error;
  }
}
function checked(name, detail) { checks.push({ name, passed: true, detail }); console.log(`PASS ${name}`); }

(async () => {
  let browser;
  let server;
  try {
    if (process.env.UI_START_SERVER === "1") {
      const port = new URL(base).port || "8000";
      server = spawn(process.env.UI_PYTHON || "python", ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", port], {
        cwd: path.resolve(__dirname, ".."), env: process.env, windowsHide: true, stdio: ["ignore", "pipe", "pipe"],
      });
      server.stdout.on("data", chunk => process.stdout.write(chunk));
      server.stderr.on("data", chunk => process.stderr.write(chunk));
      let ready = false;
      for (let attempt = 0; attempt < 100; attempt++) {
        try { const response = await fetch(`${base}/api/health`, { signal: AbortSignal.timeout(500) }); if (response.ok) { ready = true; break; } } catch { /* The app is still starting. */ }
        if (server.exitCode !== null) throw new Error(`Server exited before startup: ${server.exitCode}`);
        await new Promise(resolve => setTimeout(resolve, 200));
      }
      assert.ok(ready, "Local test server did not become ready.");
    }
    browser = await launch();
    const context = await browser.newContext({ viewport: { width: 1440, height: 1040 }, locale: "zh-CN" });
    const page = await context.newPage();
    page.on("pageerror", e => errors.push(e.message));
    await page.goto(base, { waitUntil: "networkidle" });
    await page.locator("#connection-state").getByText("服务已连接").waitFor();
    assert.equal(await page.locator("#error-banner").isVisible(), false);
    assert.notEqual(await page.locator("#metric-sessions").textContent(), "—");
    checked("initial_render", "Connected to actual backend; metrics loaded without an error banner.");
    await page.screenshot({ path: path.join(output, "01-workspace-desktop.png"), fullPage: true });

    async function send(message) {
      await page.locator("#message-input").fill(message);
      const responsePromise = page.waitForResponse(r => /\/api\/sessions\/[^/]+\/messages$/.test(new URL(r.url()).pathname) && r.request().method() === "POST");
      await page.locator("#send-button").click();
      const response = await responsePromise;
      assert.equal(response.status(), 202, await response.text());
      const run = await response.json();
      let latest;
      for (let attempt = 0; attempt < 160; attempt++) {
        const result = await page.request.get(`${base}/api/runs/${encodeURIComponent(run.id)}`);
        assert.equal(result.status(), 200);
        latest = await result.json();
        if (["completed", "failed", "waiting_human", "interrupted"].includes(latest.status)) break;
        await page.waitForTimeout(250);
      }
      assert.ok(["completed", "failed", "waiting_human", "interrupted"].includes(latest.status), "Run did not reach a reviewable state.");
      if (latest.status === "completed") await page.waitForFunction(() => !document.querySelector("#send-button").disabled);
      else await page.locator("#human-action").waitFor({ state: "visible" });
      return latest;
    }
    async function waitRun(runId, expected = "completed") {
      let run;
      for (let attempt = 0; attempt < 160; attempt++) {
        run = await (await page.request.get(`${base}/api/runs/${runId}`)).json();
        if (run.status === expected || run.status === "failed") break;
        await page.waitForTimeout(250);
      }
      assert.equal(run.status, expected, JSON.stringify(run));
      await page.waitForFunction(() => !document.querySelector("#send-button").disabled);
      return run;
    }

    await page.locator("#new-session").click();
    await page.waitForFunction(() => document.querySelector("#session-tag").textContent.startsWith("会话 "));
    const troubleshooting = await send("我的 Aster Hub S1 更新后连不上网，请帮我排查。");
    assert.equal(troubleshooting.status, "completed");
    await page.waitForFunction(() => Number(document.querySelector("#evidence-count").textContent) > 0);
    assert.ok((await page.locator(".message.assistant .message-content").last().textContent()).length > 30);
    assert.ok(await page.locator(".trace-item").count() >= 3);
    await page.waitForFunction(() => Number(document.querySelector("#metric-completed").textContent) >= 1);
    checked("conversation_and_evidence", "A real run completed, rendered its answer, citations and persisted execution trace.");
    await page.screenshot({ path: path.join(output, "02-answer-and-evidence.png"), fullPage: true });

    const before = (await (await page.request.get(`${base}/api/tickets`)).json()).items.length;
    const rejected = await send("设备还是无法连接，请帮我创建工单转人工处理。");
    assert.equal(rejected.status, "waiting_human");
    await page.locator("#human-action").waitFor({ state: "visible" });
    await page.getByRole("button", { name: "暂不创建工单", exact: true }).click();
    await waitRun(rejected.id);
    const afterReject = (await (await page.request.get(`${base}/api/tickets`)).json()).items.length;
    assert.equal(afterReject, before);
    checked("human_rejection", "Rejecting the proposed ticket resumed the task without creating a ticket.");

    const ticketRun = await send("仍然无法联网，现在请帮我创建工单。");
    assert.equal(ticketRun.status, "waiting_human");
    await page.locator("#human-action").waitFor({ state: "visible" });
    await page.screenshot({ path: path.join(output, "03-human-confirmation.png"), fullPage: true });
    await page.locator("#human-action input").last().fill("浏览器集成测试：确认转交人工处理");
    await page.getByRole("button", { name: "确认并继续", exact: true }).click();
    const approved = await waitRun(ticketRun.id);
    const tickets = (await (await page.request.get(`${base}/api/tickets`)).json()).items;
    assert.equal(tickets.length, before + 1);
    const ticket = approved.ticket || tickets.find(t => t.session_id === ticketRun.session_id);
    assert.ok(ticket?.id);
    await page.waitForFunction(id => [...document.querySelectorAll(".message.assistant .message-content")].some(n => n.textContent.includes(id)), ticket.id);
    checked("human_approval", "Approval resumed the checkpoint and created exactly one persisted ticket.");

    await page.locator('[data-view="tickets"]').click();
    const ticketRow = page.locator("tbody tr").filter({ hasText: ticket.id });
    await ticketRow.waitFor();
    await ticketRow.locator("select").selectOption("resolved");
    await ticketRow.locator("input").fill("模拟验证完成：设备已恢复连接。");
    await ticketRow.getByRole("button", { name: "保存", exact: true }).click();
    await page.getByText("工单已更新", { exact: true }).waitFor();
    const updatedTicket = (await (await page.request.get(`${base}/api/tickets`)).json()).items.find(t => t.id === ticket.id);
    assert.equal(updatedTicket.status, "resolved");
    checked("ticket_status", "The ticket page persisted a resolved status and follow-up note.");
    await page.screenshot({ path: path.join(output, "04-tickets.png"), fullPage: true });

    await page.locator('[data-view="knowledge"]').click();
    await page.locator(".knowledge-card").first().waitFor();
    const docTitle = `浏览器测试知识 ${Date.now()}`;
    await page.locator("#add-knowledge").click();
    await page.locator("#knowledge-title-input").fill(docTitle);
    await page.locator("#knowledge-category-input").fill("浏览器测试");
    await page.locator("#knowledge-text-input").fill("这是一条仅供浏览器自动化验证的模拟服务知识。测试后停用，不参与后续检索。");
    await page.locator("#save-knowledge").click();
    await page.locator("#knowledge-dialog").waitFor({ state: "hidden" });
    await page.locator("#knowledge-filter").fill(docTitle);
    const docCard = page.locator(".knowledge-card").filter({ hasText: docTitle });
    await docCard.waitFor();
    await docCard.getByRole("button", { name: "停用", exact: true }).click();
    await docCard.getByRole("button", { name: "启用", exact: true }).waitFor();
    const createdDoc = (await (await page.request.get(`${base}/api/knowledge`)).json()).items.find(d => d.title === docTitle);
    assert.equal(createdDoc.active, false);
    checked("knowledge_lifecycle", "Created a knowledge item through the editor and disabled it through the list.");
    await page.locator("#knowledge-filter").fill("");
    await page.locator("#toast").waitFor({ state: "hidden" });
    await page.screenshot({ path: path.join(output, "05-knowledge.png"), fullPage: true });

    await page.locator('[data-view="evaluation"]').click();
    await page.locator("#search-query").fill("网关可以连接5GHz无线网络吗？");
    await page.locator("#search-button").click();
    await page.waitForFunction(() => document.querySelectorAll(".comparison-card").length === 3);
    assert.ok(await page.locator(".comparison-hit").count() >= 3);
    checked("retrieval_comparison", "All three strategies returned actual backend results with latency and document scores.");
    const evaluationResponse = page.waitForResponse(r => new URL(r.url()).pathname === "/api/evaluation" && r.request().method() === "POST");
    await page.locator("#run-evaluation").click();
    const evaluationResult = await evaluationResponse;
    assert.equal(evaluationResult.status(), 200);
    const evaluationBody = await evaluationResult.json();
    await page.locator("#evaluation-report table").waitFor();
    if (evaluationBody.report?.reliability?.historical) {
      await page.locator("#evaluation-report").getByText("可靠性检查（交付验证）", { exact: false }).waitFor();
      if (evaluationBody.report.reliability.notice) await page.locator("#evaluation-report").getByText(evaluationBody.report.reliability.notice, { exact: true }).waitFor();
    }
    assert.equal(await page.locator("#evaluation-report tbody tr").count(), 3);
    checked("evaluation_report", "The evaluation button ran the real fixed-query benchmark and rendered all three strategies.");
    await page.waitForFunction(() => document.querySelector("#run-evaluation").disabled === false);
    await page.locator("#toast").waitFor({ state: "hidden" });
    await page.screenshot({ path: path.join(output, "06-evaluation.png"), fullPage: true });

    await page.locator('[data-view="workspace"]').click();
    await page.reload({ waitUntil: "networkidle" });
    await page.locator(".message.assistant").first().waitFor();
    assert.ok(await page.locator(".message").count() >= 4);
    checked("reload_persistence", "Reloading restored the selected conversation, messages and saved run.");

    await page.setViewportSize({ width: 390, height: 844 });
    await page.waitForTimeout(200);
    await page.screenshot({ path: path.join(output, "07-workspace-mobile.png"), fullPage: true });
    const horizontalOverflow = await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1);
    assert.equal(horizontalOverflow, false);
    await page.locator('[data-view="knowledge"]').click();
    await page.locator(".knowledge-card").first().waitFor();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > window.innerWidth + 1), false);
    await page.screenshot({ path: path.join(output, "08-knowledge-mobile.png"), fullPage: true });
    checked("responsive_layout", "390px mobile workspace and knowledge pages have no horizontal overflow.");
    assert.deepEqual(errors, []);
    checked("javascript_errors", "No uncaught browser JavaScript errors during the complete flow.");
    fs.writeFileSync(path.resolve(output, "../ui-smoke.json"), JSON.stringify({ generated_at: new Date().toISOString(), base_url: base, passed: checks.length, total: checks.length, checks, browser_errors: errors }, null, 2));
    await browser.close();
    if (server) server.kill();
    console.log(`Browser smoke checks passed: ${checks.length}`);
  } catch (error) {
    console.error(error);
    fs.writeFileSync(path.resolve(output, "../ui-smoke.json"), JSON.stringify({ generated_at: new Date().toISOString(), base_url: base, passed: checks.length, total: checks.length + 1, checks, browser_errors: errors, failure: String(error.stack || error) }, null, 2));
    if (browser) await browser.close();
    if (server) server.kill();
    process.exitCode = 1;
  }
})();
