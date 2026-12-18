// Causality-Preserving Graph Coarsening for Efficient LLM Reasoning
// END-TERM review deck. 16 slides, matching the mid-term deck's format.
//
// Structure the brief asked for:
//   Part I  (slides 3-5)  -- what was done up to the mid-term
//   Part II (slides 6-13) -- what was done after it
//
// Fonts and helper geometry are lifted from make_deck.js; the primary hue is
// a deep plum-violet rather than the mid-term's academic blue. FONT: Montserrat is not bundled with
// Office -- install it on the presenting machine or embed it via
// File > Options > Save > Embed fonts, otherwise text reflows.
//
// Regenerate:  node docs/make_endterm_deck.js docs/Graph_of_Thoughts_EndTerm.pptx

const pptx = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const pres = new pptx();
pres.layout = "LAYOUT_WIDE";                     // 13.3 x 7.5 in
const W = 13.3;

// --- palette ----------------------------------------------------------
// Amber, teal and rose keep their meanings from the mid-term deck
// (compression / positive result / negative result). Only the primary hue
// changes, to a violet far enough from all three that no two series in any
// chart become hard to tell apart.
const PLUM  = "4A2B7D";   // primary: deep plum-violet
const LILAC = "DDD3F0";   // its light companion
const AMBER = "D98A1F";
const TEAL  = "0F7B6C";
const ROSE  = "C0392B";
const INK   = "16181D";
const MUTE  = "63697A";
const WHITE = "FFFFFF";
const PAPER = "F7F5FB";

const F = "Montserrat";

pres.author = "Prasoon Raj, Nikhil Bansal";
pres.title  = "Causality-Preserving Graph Coarsening for Efficient LLM Reasoning";

const LOGO = ["docs/IITD-_logo.png", "docs/assets/iitd_ee_logo.png",
              "docs/assets/logo.png", "assets/iitd_ee_logo.png"]
  .map(p => path.resolve(__dirname, "..", p))
  .find(p => fs.existsSync(p));
if (!LOGO) console.warn("note: no logo found - falling back to a text lockup");
else console.log("logo:", path.relative(path.resolve(__dirname, ".."), LOGO));

function brand(s, big) {
  if (LOGO) {
    const d0 = big ? 0.92 : 0.58;
    s.addImage({ path: LOGO, x: 0.58, y: big ? 0.14 : 0.2, w: d0, h: d0 });
  } else if (big) {
    s.addText("IIT DELHI", { x: 0.55, y: 0.24, w: 2.6, h: 0.3, isTextBox: true,
      fontFace: F, fontSize: 14, bold: true, color: PLUM, charSpacing: 2, margin: 0 });
    s.addText("Department of Electrical Engineering", { x: 0.55, y: 0.56, w: 3.4, h: 0.26,
      isTextBox: true, fontFace: F, fontSize: 10, color: MUTE, margin: 0 });
  }
}

// --- template furniture ----------------------------------------------
function corner(s) {
  s.addShape(pres.ShapeType.roundRect, { x: 11.1, y: -0.55, w: 2.6, h: 1.05,
    rectRadius: 0.4, fill: { color: LILAC }, line: { width: 0 } });
  s.addShape(pres.ShapeType.roundRect, { x: 11.9, y: 0.0, w: 2.2, h: 0.62,
    rectRadius: 0.3, fill: { color: PLUM }, line: { width: 0 } });
  s.addShape(pres.ShapeType.roundRect, { x: -0.8, y: 6.95, w: 2.0, h: 0.9,
    rectRadius: 0.35, fill: { color: PLUM }, line: { width: 0 } });
  s.addShape(pres.ShapeType.roundRect, { x: 0.35, y: 7.2, w: 3.0, h: 0.8,
    rectRadius: 0.35, fill: { color: LILAC }, line: { width: 0 } });
}
function head(s, text) {
  corner(s);
  if (LOGO) s.addImage({ path: LOGO, x: 12.02, y: 0.72, w: 0.62, h: 0.62 });
  s.addText(text, { x: 0.62, y: 0.26, w: W - 3.4, h: 0.66, isTextBox: true,
    fontFace: F, fontSize: 30, bold: true, color: PLUM, margin: 0 });
  const rw = Math.min(6.6, 0.30 * text.length + 1.1);
  s.addShape(pres.ShapeType.line, { x: 0.68, y: 1.0, w: rw, h: 0,
    line: { color: INK, width: 1.6 } });
  s.addShape(pres.ShapeType.ellipse, { x: 0.6, y: 0.94, w: 0.13, h: 0.13,
    fill: { color: INK }, line: { width: 0 } });
  s.addShape(pres.ShapeType.ellipse, { x: 0.68 + rw - 0.06, y: 0.94, w: 0.13, h: 0.13,
    fill: { color: INK }, line: { width: 0 } });
}
function sub(s, text, x, y, w, color) {
  s.addText(text, { x, y, w: w || 6.4, h: 0.34, isTextBox: true, fontFace: F,
    fontSize: 15.5, bold: true, color: color || PLUM, margin: 0 });
}
function bullets(s, items, x, y, w, h, size, color) {
  s.addText(items.map((t, i) => ({ text: t,
      options: { bullet: { indent: 10 }, breakLine: i !== items.length - 1 } })),
    { x, y, w, h, isTextBox: true, fontFace: F, fontSize: size || 15,
      color: color || INK, paraSpaceAfter: 4, margin: 0, lineSpacingMultiple: 1.04 });
}
function cite(s, text) {
  s.addText(text, { x: 4.6, y: 6.8, w: 8.2, h: 0.3, isTextBox: true, fontFace: F,
    fontSize: 10.5, italic: true, color: MUTE, align: "right", margin: 0 });
}
function card(s, x, y, w, h, fill, border) {
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.05,
    fill: { color: fill || WHITE }, line: { color: border || "DFD9EA", width: 1 } });
}
function tbl(s, header, rows, x, y, w, colW, hi, rowH, fs) {
  const t = [header.map(c => ({ text: c,
    options: { bold: true, color: WHITE, fill: { color: PLUM } } }))];
  rows.forEach((r, i) => t.push(r.map((c, j) => ({ text: c, options: {
    bold: (hi !== undefined && i === hi) || j === 0,
    color: (hi !== undefined && i === hi) ? AMBER : INK,
    fill: { color: (hi !== undefined && i === hi) ? "FDF3E3" : (i % 2 ? WHITE : PAPER) } } }))));
  s.addTable(t, { x, y, w, colW, rowH: rowH || 0.36, fontFace: F, fontSize: fs || 12,
    border: { type: "solid", color: "E0D9EC", pt: 1 }, valign: "middle" });
}
// Shared chart frame so every chart in the deck looks identical.
function chartOpts(extra) {
  return Object.assign({
    showTitle: true, titleFontFace: F, titleFontSize: 11, titleColor: INK,
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 8.5,
    dataLabelFontFace: F, dataLabelColor: INK,
    catAxisLabelColor: MUTE, valAxisLabelColor: MUTE,
    catAxisLabelFontSize: 9.5, valAxisLabelFontSize: 8.5,
    catAxisLabelFontFace: F, valAxisLabelFontFace: F,
    valGridLine: { color: "EDF0F7", size: 1 }, catGridLine: { style: "none" },
    chartArea: { fill: { color: WHITE } },
  }, extra || {});
}
// Big number + caption, for stat callouts.
function stat(s, x, y, w, value, label, color) {
  s.addText(value, { x, y, w, h: 0.56, isTextBox: true, fontFace: F, fontSize: 30,
    bold: true, color: color || PLUM, align: "center", margin: 0 });
  s.addText(label, { x, y: y + 0.58, w, h: 0.52, isTextBox: true, fontFace: F,
    fontSize: 10.5, color: MUTE, align: "center", margin: 0, lineSpacingMultiple: 1.04 });
}
// Part divider, in the same visual language as the rest of the deck.
function divider(s, num, title, kicker, items) {
  s.background = { color: PLUM };
  s.addShape(pres.ShapeType.roundRect, { x: 11.3, y: -0.6, w: 2.6, h: 1.1,
    rectRadius: 0.4, fill: { color: "6239A8" }, line: { width: 0 } });
  s.addShape(pres.ShapeType.roundRect, { x: -0.8, y: 6.9, w: 2.4, h: 1.0,
    rectRadius: 0.35, fill: { color: "6239A8" }, line: { width: 0 } });
  if (LOGO) s.addImage({ path: LOGO, x: 12.1, y: 0.42, w: 0.66, h: 0.66 });

  s.addText(num, { x: 1.0, y: 1.9, w: 1.6, h: 1.15, isTextBox: true, fontFace: F,
    fontSize: 66, bold: true, color: "9272D8", margin: 0 });
  s.addText(title, { x: 1.0, y: 3.08, w: 10.4, h: 0.76, isTextBox: true, fontFace: F,
    fontSize: 32, bold: true, color: WHITE, margin: 0 });
  s.addText(kicker, { x: 1.0, y: 3.92, w: 10.4, h: 0.42, isTextBox: true, fontFace: F,
    fontSize: 14.5, color: LILAC, margin: 0 });
  items.forEach((it, i) => {
    const slot = 10.8 / items.length;
    const x = 1.0 + i * slot;
    const w = slot - 0.45;
    s.addShape(pres.ShapeType.line, { x, y: 4.82, w: w, h: 0,
      line: { color: "9272D8", width: 1.4 } });
    s.addText(it, { x, y: 4.96, w, h: 1.1, isTextBox: true, fontFace: F,
      fontSize: 11.5, color: WHITE, margin: 0, lineSpacingMultiple: 1.08 });
  });
}

// =====================================================================
// 1  Title
// =====================================================================
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  corner(s);
  brand(s, true);
  s.addShape(pres.ShapeType.roundRect, { x: 0.75, y: 1.15, w: 11.8, h: 4.95,
    rectRadius: 0.05, fill: { color: WHITE }, line: { color: INK, width: 1.2 } });

  s.addText("Causality-Preserving Graph Coarsening\nfor Efficient LLM Reasoning",
    { x: 1.3, y: 1.65, w: 10.7, h: 1.5, isTextBox: true, fontFace: F, fontSize: 29,
      bold: true, color: PLUM, align: "center", lineSpacingMultiple: 1.14, margin: 0 });
  s.addText("End Term Review", { x: 1.3, y: 3.22, w: 10.7, h: 0.42, isTextBox: true,
    fontFace: F, fontSize: 18, bold: true, color: INK, align: "center", margin: 0 });

  s.addText("Presented by  -  Prasoon Raj (2023EE10708),  Nikhil Bansal (2023EE10787)",
    { x: 1.3, y: 4.0, w: 10.7, h: 0.32, isTextBox: true, fontFace: F,
      fontSize: 13, color: INK, align: "center", margin: 0 });
  s.addText("Guided by  -  Subhanu Halder (PhD Scholar)", { x: 1.3, y: 4.44, w: 10.7, h: 0.32,
    isTextBox: true, fontFace: F, fontSize: 13, color: INK, align: "center", margin: 0 });
  s.addText("Supervisor  -  Prof. Sandeep Kumar", { x: 1.3, y: 4.88, w: 10.7, h: 0.32,
    isTextBox: true, fontFace: F, fontSize: 13, color: INK, align: "center", margin: 0 });
  s.addText("Department of Electrical Engineering,  Indian Institute of Technology Delhi",
    { x: 1.3, y: 5.45, w: 10.7, h: 0.3, isTextBox: true, fontFace: F,
      fontSize: 11, color: MUTE, align: "center", margin: 0 });

  s.addNotes("End-term review. Part I recaps the replication and cost measurement reported at mid-term. Part II is the work since: a full twelve-configuration matrix, the problem-size crossover, the node count in closed form, and the rejection of step entropy as a pruning criterion.");
}

// =====================================================================
// 2  Problem statement
// =====================================================================
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  head(s, "Problem Statement");

  sub(s, "Why reasoning cost is the binding constraint", 0.75, 1.3, 6.6);
  bullets(s, [
    "A language model spends identical computation on every token, and cannot allocate more effort to a harder question.",
    "Structured prompting - Chain, Tree and Graph of Thoughts - buys accuracy by generating many intermediate thoughts.",
    "Cost factorises as |V| x tokens per vertex. Chain compression acts only on the second factor; a graph also has the first.",
    "We measure Graph of Thoughts at 15x the tokens of direct prompting on 64-element sorting.",
  ], 0.75, 1.8, 6.6, 2.5, 13);

  card(s, 0.75, 4.5, 6.6, 1.8, "FDF3E3", "E8C98C");
  s.addText("OBJECTIVE", { x: 1.0, y: 4.68, w: 6.1, h: 0.28, isTextBox: true,
    fontFace: F, fontSize: 11, bold: true, color: AMBER, charSpacing: 1, margin: 0 });
  s.addText("Compress the reasoning graph - reducing both the number of vertices and the tokens per vertex - while preserving the causal dependencies that carry information to the final answer.",
    { x: 1.0, y: 5.0, w: 6.1, h: 1.15, isTextBox: true, fontFace: F,
      fontSize: 12.5, bold: true, color: INK, margin: 0, lineSpacingMultiple: 1.08 });

  s.addChart(pres.ChartType.bar, [{
    name: "Mean tokens", labels: ["IO", "CoT", "CoT-SC", "ToT", "GoT"],
    values: [520, 1169, 887, 2184, 7850],
  }], chartOpts({
    x: 7.7, y: 1.5, w: 4.9, h: 4.8, barDir: "col",
    chartColors: [MUTE, MUTE, MUTE, PLUM, AMBER],
    title: "Mean tokens per instance (64-element sorting)",
    showLegend: false,
  }));

  cite(s, "Qwen2.5-7B-Instruct, vLLM, 100 instances per scheme");
  s.addNotes("Graph of Thoughts consumes 7,850 tokens per instance against 520 for direct prompting - fifteen times, and 3.6x Tree of Thoughts. The question this project asks is how much of that graph is actually necessary.");
}

// =====================================================================
// 3  DIVIDER - Part I
// =====================================================================
{
  const s = pres.addSlide();
  divider(s, "I", "Work up to the Mid-Term Review",
    "Replication, structural verification, and locating where the cost accumulates",
    ["REPLICATION FRAMEWORK\nFive schemes on one controller, one backend, one scorer",
     "STRUCTURAL VERIFICATION\nVolume, latency and aggregation count reproduced exactly",
     "COST CHARACTERISATION\n65% of the Graph of Thoughts budget is aggregation"]);
  s.addNotes("Part I is a recap of what was presented at mid-term, in three slides.");
}

// =====================================================================
// 4  Up to mid-term: structural claims
// =====================================================================
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  head(s, "Up to Mid-Term  |  Structure");

  sub(s, "Structural claims are model-independent - and reproduced exactly", 0.75, 1.3, 11.2);

  tbl(s, ["Scheme", "Volume", "Latency", "Aggregations"],
    [["IO", "1.0", "1.0", "0"],
     ["CoT", "2.0", "2.0", "0"],
     ["CoT-SC", "2.0", "2.0", "0"],
     ["ToT", "5.3", "5.3", "0"],
     ["GoT", "20.0", "9.0", "30"]],
    0.75, 1.85, 5.9, [1.7, 1.4, 1.4, 1.4], 4, 0.42, 12.5);

  card(s, 0.75, 4.45, 5.9, 1.85, PAPER);
  bullets(s, [
    "Volume counts prior thoughts with a causal path to the answer; latency counts sequential model calls.",
    "Both are properties of the graph, so a deviation would indicate a defect - not a finding.",
    "GoT is the only scheme that aggregates. Every other scheme reports exactly zero.",
  ], 1.0, 4.62, 5.4, 1.55, 11);

  s.addChart(pres.ChartType.bar, [
    { name: "Volume",  labels: ["IO", "CoT", "CoT-SC", "ToT", "GoT"], values: [1, 2, 2, 5.3, 20] },
    { name: "Latency", labels: ["IO", "CoT", "CoT-SC", "ToT", "GoT"], values: [1, 2, 2, 5.3, 9] },
  ], chartOpts({
    x: 7.1, y: 1.85, w: 5.5, h: 4.45, barDir: "col", barGrouping: "clustered",
    chartColors: [AMBER, PLUM], title: "Volume vs latency per scheme",
    showLegend: true, legendPos: "b", legendFontSize: 9.5, legendFontFace: F,
  }));

  s.addNotes("The gap between the amber and blue bars for GoT is the whole point of the paper: high volume at low latency. Every other scheme has the bars equal, because a chain or a tree discards what it computes.");
}

// =====================================================================
// 5  Up to mid-term: quality and cost
// =====================================================================
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  head(s, "Up to Mid-Term  |  Quality & Cost");

  sub(s, "The paper's quality claim did not reproduce at 7B", 0.75, 1.3, 11.2);

  s.addChart(pres.ChartType.bar, [{
    name: "Error scope", labels: ["IO", "CoT", "CoT-SC", "ToT", "GoT"],
    values: [9.83, 10.34, 8.17, 7.45, 8.28],
  }], chartOpts({
    x: 0.75, y: 1.8, w: 5.7, h: 3.0, barDir: "col",
    chartColors: [MUTE, MUTE, MUTE, TEAL, ROSE],
    title: "Mean error scope, 100 instances (lower is better)",
    showLegend: false,
  }));

  s.addChart(pres.ChartType.bar, [{
    name: "Tokens", labels: ["Chunk sort", "Merge 1", "Merge 2", "Refine"],
    values: [1580, 2890, 2210, 1230],
  }], chartOpts({
    x: 6.8, y: 1.8, w: 5.8, h: 3.0, barDir: "bar",
    chartColors: [PLUM, AMBER, AMBER, PLUM],
    title: "Where the tokens go - aggregation is 65% of the budget",
    showLegend: false,
  }));

  card(s, 0.75, 4.95, 5.7, 1.35, PAPER);
  s.addText([
    { text: "Structure helps. ", options: { bold: true, color: TEAL } },
    { text: "GoT improves on direct prompting by 15.8%, and every structural claim holds. But ToT reached 11.1% lower error at 3.6x fewer tokens.", options: { color: INK } },
  ], { x: 1.0, y: 5.12, w: 5.2, h: 1.05, isTextBox: true, fontFace: F,
       fontSize: 12, margin: 0, lineSpacingMultiple: 1.06 });

  card(s, 6.8, 4.95, 5.8, 1.35, "FDF3E3", "E8C98C");
  s.addText([
    { text: "Uniform pruning fails. ", options: { bold: true, color: AMBER } },
    { text: "Cutting cost ninefold raised error to 10.50 - worse than using no reasoning structure at all. Lowering k is structure-blind.", options: { color: INK } },
  ], { x: 7.05, y: 5.12, w: 5.3, h: 1.05, isTextBox: true, fontFace: F,
       fontSize: 12, margin: 0, lineSpacingMultiple: 1.06 });

  s.addNotes("An earlier run had GoT ahead by 17.8%. That margin was an artefact of our own ToT being unable to reject a refinement that worsened the answer. Correcting it reversed the result - a negative result that survives a corrected baseline is stronger evidence than the original confirmation.");
}

// =====================================================================
// 6  DIVIDER - Part II
// =====================================================================
{
  const s = pres.addSlide();
  divider(s, "II", "Work after the Mid-Term Review",
    "A complete replication matrix, the node count in closed form, and one criterion ruled out",
    ["PROBLEM SIZE\nGoT overtakes ToT at 128 elements - the margin scales",
     "GRAPH OF OPERATIONS\n|V| in closed form; the published setting is mis-tuned",
     "STEP ENTROPY\nTested as a pruning criterion, and rejected on evidence"]);
  s.addNotes("Part II is the new work, in eight slides.");
}

// =====================================================================
// 7  What was done after the mid-term
// =====================================================================
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  head(s, "After Mid-Term  |  Overview");

  sub(s, "Five workstreams completed since the mid-term review", 0.75, 1.3, 11.2);

  const rows = [
    ["1", "Full replication matrix", "Twelve configurations: three problem sizes, two tasks, two parameter sweeps. 0% parse failures throughout.", TEAL],
    ["2", "Problem-size sweep", "GoT loses at 32 and 64 elements but WINS at 128. The crossover is a new result.", TEAL],
    ["3", "Graph of Operations reparameterised", "|V| and the aggregation count in closed form. The default chunk count is not optimal.", AMBER],
    ["4", "Step entropy as a vertex criterion", "Audited, reproduced, and rejected: it selects the wrong steps.", ROSE],
    ["5", "Reasoning effort and sample selection", "Two external methods reproduced on the accuracy-versus-cost plane.", TEAL],
  ];
  rows.forEach((r, i) => {
    const y = 1.9 + i * 0.9;
    card(s, 0.75, y, 11.85, 0.78, i % 2 ? WHITE : PAPER);
    s.addShape(pres.ShapeType.ellipse, { x: 0.98, y: y + 0.19, w: 0.4, h: 0.4,
      fill: { color: r[3] }, line: { width: 0 } });
    s.addText(r[0], { x: 0.98, y: y + 0.24, w: 0.4, h: 0.3, isTextBox: true,
      fontFace: F, fontSize: 13, bold: true, color: WHITE, align: "center", margin: 0 });
    s.addText(r[1], { x: 1.55, y: y + 0.1, w: 3.9, h: 0.58, isTextBox: true,
      fontFace: F, fontSize: 12.5, bold: true, color: r[3], margin: 0,
      lineSpacingMultiple: 1.02, valign: "middle" });
    s.addText(r[2], { x: 5.6, y: y + 0.1, w: 6.8, h: 0.58, isTextBox: true,
      fontFace: F, fontSize: 11.5, color: INK, margin: 0,
      lineSpacingMultiple: 1.02, valign: "middle" });
  });

  cite(s, "All runs: Qwen2.5-7B-Instruct, vLLM 0.7.3, one RTX A6000, 100 instances");
  s.addNotes("The replication was also re-run end to end on a freshly downloaded copy of the model. Four of the five schemes reproduced bit-identically; GoT moved from 8.28 to 8.01, which we report as two samples rather than replacing one digit with another.");
}

// =====================================================================
// 8  Problem size: the crossover
// =====================================================================
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  head(s, "After Mid-Term  |  Problem Size");

  sub(s, "GoT's advantage grows with problem size, and overtakes ToT at 128", 0.75, 1.3, 11.2);

  s.addChart(pres.ChartType.bar, [{
    name: "GoT error relative to ToT (%)",
    labels: ["32 elements", "64 elements", "128 elements"],
    values: [18.1, 7.5, -17.8],
  }], chartOpts({
    x: 0.75, y: 1.82, w: 6.5, h: 4.0, barDir: "col",
    chartColors: [ROSE, ROSE, TEAL],
    title: "GoT error relative to ToT - negative means GoT is better",
    showLegend: false,
  }));

  tbl(s, ["Size", "ToT", "GoT", "Winner"],
    [["32", "1.77", "2.09", "ToT"],
     ["64", "7.45", "8.01", "ToT"],
     ["128", "26.89", "22.11", "GoT"]],
    7.55, 1.9, 5.05, [1.25, 1.2, 1.2, 1.4], 2, 0.44, 12.5);

  card(s, 7.55, 3.8, 5.05, 2.0, "E8F3F1", "9CC9C1");
  s.addText("A clean monotone trend", { x: 7.8, y: 3.96, w: 4.6, h: 0.3,
    isTextBox: true, fontFace: F, fontSize: 12.5, bold: true, color: TEAL, margin: 0 });
  s.addText("The crossover sits between 64 and 128 elements. On the 64-element problem alone, GoT looks like an expensive mistake. Run the same graph on a problem twice the size and it is the best scheme on the board.",
    { x: 7.8, y: 4.3, w: 4.6, h: 1.4, isTextBox: true, fontFace: F,
      fontSize: 11.5, color: INK, margin: 0, lineSpacingMultiple: 1.08 });

  cite(s, "100 instances per size.  64-element GoT: 8.28 (mid-term) and 8.01 (re-run) are two samples of one configuration");
  s.addNotes("This overturns the single-size conclusion of the mid-term review. The honest claim is not that ToT beats GoT, but that GoT's structure only pays for itself once the problem is large enough to need it - and we now have three points establishing where that threshold sits.");
}

// =====================================================================
// 9  Set intersection
// =====================================================================
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  head(s, "After Mid-Term  |  Second Task");

  sub(s, "On set intersection, GoT dominates outright", 0.75, 1.3, 11.2);

  s.addChart(pres.ChartType.bar, [{
    name: "Error scope", labels: ["IO", "CoT", "CoT-SC", "ToT", "GoT"],
    values: [4.73, 4.31, 3.74, 3.29, 1.08],
  }], chartOpts({
    x: 0.75, y: 1.82, w: 6.5, h: 3.15, barDir: "col",
    chartColors: [MUTE, MUTE, MUTE, PLUM, TEAL],
    title: "Set intersection, 32 elements - mean error scope (lower is better)",
    showLegend: false,
  }));

  card(s, 0.75, 5.1, 6.5, 1.2, "E8F3F1", "9CC9C1");
  s.addText("Set intersection decomposes into independent sub-results that MUST be combined - exactly the shape aggregation is for. Sorting can be done sequentially; this cannot.",
    { x: 1.0, y: 5.26, w: 6.0, h: 0.9, isTextBox: true, fontFace: F,
      fontSize: 12, color: INK, margin: 0, lineSpacingMultiple: 1.08 });

  card(s, 7.55, 1.82, 5.05, 4.48, PAPER);
  s.addText("GoT against the best baseline", { x: 7.8, y: 1.98, w: 4.55, h: 0.3,
    isTextBox: true, fontFace: F, fontSize: 12, bold: true, color: PLUM, margin: 0 });
  stat(s, 7.72, 2.4, 4.7, "-67%", "error scope against ToT\n1.08 against 3.29", TEAL);
  stat(s, 7.72, 3.68, 4.7, "30% vs 5%", "exact-match accuracy -\nsix times ToT's", TEAL);
  stat(s, 7.72, 4.96, 4.7, "2.7x", "the token cost of ToT,\nand worth paying", AMBER);

  cite(s, "100 instances, official set_intersection_032 input file");
  s.addNotes("This is the first configuration in the project where GoT is unambiguously worth its cost, and it is the strongest argument that graph-structured reasoning is worth optimising rather than abandoning.");
}

// =====================================================================
// 10  Node count - answering the question put to us
// =====================================================================
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  head(s, "After Mid-Term  |  Node Count");

  sub(s, "How many nodes the graph builds, and what determines it", 0.75, 1.3, 11.2);

  s.addText("Nodes realised, by model", { x: 0.75, y: 1.78, w: 6.1, h: 0.28,
    isTextBox: true, fontFace: F, fontSize: 12, bold: true, color: PLUM, margin: 0 });
  tbl(s, ["Model", "Parse fail", "|V|", "Aggs"],
    [["Qwen2.5-7B-Instruct", "0%", "65", "30"],
     ["R1-Distill-7B", "51-55%", "55", "20"],
     ["TinyLlama-1.1B", "45-53%", "33 / 55", "0 / 20"]],
    0.75, 2.12, 6.1, [2.5, 1.3, 1.1, 1.2], 0, 0.42, 11.5);

  card(s, 0.75, 3.74, 6.1, 1.22, PAPER);
  s.addText("65 is what the plan SPECIFIES. A run reaches it only if the parser can read the model's output - otherwise thoughts are marked invalid, keep-best has nothing to rank, and the graph degrades into a tree.",
    { x: 1.0, y: 3.9, w: 5.6, h: 0.95, isTextBox: true, fontFace: F,
      fontSize: 11, color: INK, margin: 0, lineSpacingMultiple: 1.06 });

  s.addText("The 65 thoughts, itemised", { x: 0.75, y: 5.08, w: 6.1, h: 0.28,
    isTextBox: true, fontFace: F, fontSize: 12, bold: true, color: PLUM, margin: 0 });
  s.addText("1 input  +  4 split  +  12 chunk sorts  +  30 aggregations  +  10 refinements  +  8 keep-best copies   =   65 thoughts, 94 edges, 15 operations",
    { x: 0.75, y: 5.42, w: 6.1, h: 0.85, isTextBox: true, fontFace: F,
      fontSize: 11.5, color: INK, margin: 0, lineSpacingMultiple: 1.1 });

  card(s, 7.15, 1.78, 5.45, 1.3, "FDF3E3", "E8C98C");
  s.addText("IN CLOSED FORM", { x: 7.4, y: 1.92, w: 4.95, h: 0.26, isTextBox: true,
    fontFace: F, fontSize: 10.5, bold: true, color: AMBER, charSpacing: 1, margin: 0 });
  s.addText("aggregations = k ( m - 1 )        |V| = 16 m + 1",
    { x: 7.4, y: 2.24, w: 4.95, h: 0.34, isTextBox: true, fontFace: F,
      fontSize: 13, bold: true, color: INK, margin: 0 });
  s.addText("m = chunk count,  k = candidates per aggregation. Fits every measurement exactly.",
    { x: 7.4, y: 2.64, w: 4.95, h: 0.36, isTextBox: true, fontFace: F,
      fontSize: 10, color: MUTE, margin: 0, lineSpacingMultiple: 1.04 });

  s.addChart(pres.ChartType.bar, [
    { name: "|V|", labels: ["m = 2", "m = 4", "m = 8"], values: [33, 65, 129] },
    { name: "Aggregations", labels: ["m = 2", "m = 4", "m = 8"], values: [10, 30, 70] },
  ], chartOpts({
    x: 7.15, y: 3.18, w: 5.45, h: 3.1, barDir: "col", barGrouping: "clustered",
    chartColors: [PLUM, AMBER], title: "Graph size against chunk count (k = 10)",
    showLegend: true, legendPos: "b", legendFontSize: 9.5, legendFontFace: F,
  }));

  s.addNotes("A binary merge tree over m chunks contains exactly m-1 internal merges, and each merge is attempted k times. So the headline 30 aggregations is ten candidates at each of three merges - not a count of operations. That distinction is what had been misreported as 15 in our earlier notes. Both identities were constant across all 100 instances, so they are structural rather than averages.");
}

// =====================================================================
// 11  The coarsening thesis, measured
// =====================================================================
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  head(s, "After Mid-Term  |  Key Result");

  sub(s, "Fewer, larger merges beat more, smaller ones - on both axes at once", 0.75, 1.3, 11.2);

  s.addChart(pres.ChartType.bar, [{
    name: "Error scope", labels: ["2 chunks", "4 chunks (default)", "8 chunks"],
    values: [7.30, 8.04, 8.20],
  }], chartOpts({
    x: 0.75, y: 1.82, w: 5.85, h: 2.3, barDir: "col",
    chartColors: [TEAL, MUTE, ROSE],
    title: "Error scope (lower is better)", showLegend: false,
  }));

  s.addChart(pres.ChartType.bar, [{
    name: "Tokens", labels: ["2 chunks", "4 chunks (default)", "8 chunks"],
    values: [5361, 7917, 11088],
  }], chartOpts({
    x: 0.75, y: 4.2, w: 5.85, h: 2.1, barDir: "col",
    chartColors: [TEAL, MUTE, ROSE],
    title: "Mean tokens per instance", showLegend: false,
  }));

  card(s, 6.95, 1.82, 5.65, 2.15, "E8F3F1", "9CC9C1");
  s.addText("No trade-off is being made", { x: 7.2, y: 1.99, w: 5.15, h: 0.3,
    isTextBox: true, fontFace: F, fontSize: 12.5, bold: true, color: TEAL, margin: 0 });
  s.addText("Halving the chunk count from 4 to 2 lowers error by 9.2% AND cuts tokens by 32% at the same time. Doubling to 8 chunks instead doubles |V| and makes the answer worse.",
    { x: 7.2, y: 2.36, w: 5.15, h: 1.45, isTextBox: true, fontFace: F,
      fontSize: 12, color: INK, margin: 0, lineSpacingMultiple: 1.08 });

  card(s, 6.95, 4.15, 5.65, 2.15, "FDF3E3", "E8C98C");
  s.addText("The published setting is mis-tuned", { x: 7.2, y: 4.32, w: 5.15, h: 0.3,
    isTextBox: true, fontFace: F, fontSize: 12.5, bold: true, color: AMBER, margin: 0 });
  s.addText("At 7.30, the 2-chunk graph beats the corrected ToT baseline of 7.45 on the same problem - the first time GoT reaches the ToT frontier. The scheme was never the problem; the granularity was.",
    { x: 7.2, y: 4.69, w: 5.15, h: 1.5, isTextBox: true, fontFace: F,
      fontSize: 12, color: INK, margin: 0, lineSpacingMultiple: 1.08 });

  cite(s, "GoT only, 64-element sorting, 100 instances, k = 10");
  s.addNotes("This is the project's central claim measured directly rather than argued: there is slack in the Graph of Operations, and contracting it improves cost and quality together. Contraction is precisely the move from many small merges to fewer large ones, so this is direct evidence that contraction is the right operator - and the chunk sweep demonstrates it without any learned component at all.");
}

// =====================================================================
// 12  Step entropy - tested and rejected
// =====================================================================
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  head(s, "After Mid-Term  |  Entropy");

  sub(s, "Step entropy was tested as a vertex criterion, and rejected", 0.75, 1.3, 11.2);

  s.addChart(pres.ChartType.bar, [
    { name: "Low entropy pruned (the method)", labels: ["prune 50%", "prune 80%"], values: [40.6, 21.8] },
    { name: "High entropy pruned (control)",   labels: ["prune 50%", "prune 80%"], values: [50.5, 38.6] },
    { name: "Random pruned (control)",         labels: ["prune 50%", "prune 80%"], values: [41.6, 28.7] },
  ], chartOpts({
    x: 0.75, y: 1.82, w: 6.6, h: 4.0, barDir: "col", barGrouping: "clustered",
    chartColors: [PLUM, AMBER, MUTE],
    title: "Accuracy when the answer must come from the pruned chain (n = 101)",
    showLegend: true, legendPos: "b", legendFontSize: 9, legendFontFace: F,
  }));

  card(s, 7.65, 1.82, 4.95, 1.98, PAPER);
  s.addText("An answer leak, found by audit", { x: 7.9, y: 1.98, w: 4.45, h: 0.3,
    isTextBox: true, fontFace: F, fontSize: 12, bold: true, color: PLUM, margin: 0 });
  s.addText("The reasoning model's chat template pre-opens its think block, so our extractor treated the model's final recap as reasoning. Low-entropy pruning deleted the answer; high-entropy pruning handed it back. All earlier entropy results were withdrawn.",
    { x: 7.9, y: 2.32, w: 4.45, h: 1.4, isTextBox: true, fontFace: F,
      fontSize: 10.5, color: INK, margin: 0, lineSpacingMultiple: 1.06 });

  card(s, 7.65, 3.98, 4.95, 1.9, "FBEAE8", "DDA7A0");
  s.addText("The criterion is inverted", { x: 7.9, y: 4.14, w: 4.45, h: 0.3,
    isTextBox: true, fontFace: F, fontSize: 12, bold: true, color: ROSE, margin: 0 });
  s.addText("At 80% pruning, low entropy solves 22 of 101 against high entropy's 39 - exact McNemar p = 0.0009. Low-entropy steps are confident derivations, whose results later steps depend on.",
    { x: 7.9, y: 4.48, w: 4.45, h: 1.3, isTextBox: true, fontFace: F,
      fontSize: 10.5, color: INK, margin: 0, lineSpacingMultiple: 1.06 });

  s.addText("Not adopted as the vertex criterion for coarsening.",
    { x: 7.65, y: 6.0, w: 4.95, h: 0.3, isTextBox: true, fontFace: F,
      fontSize: 11, bold: true, color: ROSE, align: "center", margin: 0 });

  cite(s, "DeepSeek-R1-Distill-7B, MATH-500 levels 4-5, leak-free chains");
  s.addNotes("The two controls are not optional: removing 80% of the steps barely hurting says nothing about entropy unless removing a DIFFERENT 80% hurts. Adding them is what revealed the result. Our graph vertices are short, dense, deterministic intermediate results - exactly what entropy would mark as removable.");
}

// =====================================================================
// 13  Reasoning effort and sample selection
// =====================================================================
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  head(s, "After Mid-Term  |  Cost vs Accuracy");

  sub(s, "Two external methods, reproduced on the plane this project is judged on", 0.75, 1.3, 11.2);

  s.addChart(pres.ChartType.bar, [{
    name: "Problems solved (of 100)",
    labels: ["low - 299 tok", "medium - 1,221 tok", "high - 4,997 tok"],
    values: [85, 94, 90],
  }], chartOpts({
    x: 0.75, y: 1.9, w: 5.85, h: 3.45, barDir: "col",
    chartColors: [MUTE, TEAL, ROSE],
    title: "gpt-oss-20b reasoning effort, MATH-500 (n = 100)",
    showLegend: false, valAxisMinVal: 80, valAxisMaxVal: 100,
  }));

  card(s, 0.75, 5.5, 5.85, 0.82, PAPER);
  s.addText("Accuracy peaks at MEDIUM and falls at high, which spends 4.1x the tokens. Effort buys more steps, not longer ones.",
    { x: 1.0, y: 5.64, w: 5.35, h: 0.58, isTextBox: true, fontFace: F,
      fontSize: 11, color: INK, margin: 0, lineSpacingMultiple: 1.06 });

  s.addChart(pres.ChartType.bar, [{
    name: "Accuracy (%)",
    labels: ["Think@48 275k", "Cons@48 553k", "Self-Cert 279k", "Long@48 553k"],
    values: [82.3, 83.1, 80.7, 80.6],
  }], chartOpts({
    x: 6.95, y: 1.9, w: 5.65, h: 3.45, barDir: "col",
    chartColors: [TEAL, PLUM, MUTE, MUTE],
    title: "Best-of-n sample selection, 90 competition problems",
    showLegend: false, valAxisMinVal: 76, valAxisMaxVal: 86,
  }));

  card(s, 6.95, 5.5, 5.65, 0.82, "E8F3F1", "9CC9C1");
  s.addText("Think@48 matches self-consistency at HALF the cost, by ranking samples from a 50-token prefix.",
    { x: 7.2, y: 5.64, w: 5.15, h: 0.58, isTextBox: true, fontFace: F,
      fontSize: 11, color: INK, margin: 0, lineSpacingMultiple: 1.06 });

  s.addNotes("Both support the premise behind coarsening: a cheap signal computed early can predict which generated material is worth paying for. Think@n does it across samples; the chunk sweep shows the same holds within one graph. The 0.8-point gap to Cons@48 is 0.7 problems out of 90 - not a difference this experiment can resolve.");
}

// =====================================================================
// 14  Conclusions
// =====================================================================
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  head(s, "Conclusions");

  sub(s, "What changed since the mid-term review", 0.75, 1.3, 6.0);
  bullets(s, [
    "GoT's benefit scales with problem difficulty - it overtakes ToT at 128 elements, and dominates on set intersection.",
    "The published Graph of Operations is mis-tuned: 2 chunks beat 4 on error AND cost, and reach the ToT frontier.",
    "|V| and the aggregation count are closed forms, depending on the model only through its parse-failure rate.",
    "Step entropy is rejected as a vertex criterion - significantly worse than its own control, p = 0.0009.",
  ], 0.75, 1.82, 6.0, 2.85, 12);

  card(s, 0.75, 4.85, 6.0, 1.45, "E8F3F1", "9CC9C1");
  s.addText("The contribution is now well posed", { x: 1.0, y: 5.0, w: 5.5, h: 0.28,
    isTextBox: true, fontFace: F, fontSize: 12, bold: true, color: TEAL, margin: 0 });
  s.addText("Contraction - fewer, larger merges - is the operator the evidence points to, and the chunk sweep shows it improves both axes before any learning is involved.",
    { x: 1.0, y: 5.32, w: 5.5, h: 0.88, isTextBox: true, fontFace: F,
      fontSize: 11.5, color: INK, margin: 0, lineSpacingMultiple: 1.06 });

  sub(s, "The project in four numbers", 7.1, 1.3, 5.5);
  const facts = [
    ["12", "configurations measured, across\n3 problem sizes and 2 tasks", PLUM],
    ["0.0%", "parse failures in every block, so\nno result is distorted by bad output", TEAL],
    ["-67%", "error on set intersection against\nthe best baseline, at 2.7x its tokens", TEAL],
    ["7.30", "2-chunk GoT, against ToT's 7.45 -\nthe frontier reached by contraction", AMBER],
  ];
  facts.forEach((p, i) => {
    const x = 7.1 + (i % 2) * 2.8;
    const y = 1.86 + Math.floor(i / 2) * 2.26;
    card(s, x, y, 2.65, 2.1, i % 3 === 0 ? PAPER : WHITE);
    s.addText(p[0], { x: x + 0.1, y: y + 0.22, w: 2.45, h: 0.66, isTextBox: true,
      fontFace: F, fontSize: 30, bold: true, color: p[2], align: "center", margin: 0 });
    s.addText(p[1], { x: x + 0.14, y: y + 0.98, w: 2.37, h: 1.0, isTextBox: true,
      fontFace: F, fontSize: 10, color: MUTE, align: "center", margin: 0,
      lineSpacingMultiple: 1.08 });
  });

  s.addNotes("The honest summary is that the mid-term's headline - ToT beats GoT - was true only at the size we had measured. The matrix replaces it with something more useful: a threshold, a mis-tuned parameter, and a closed form for the graph size.");
}

// =====================================================================
// 15  References
// =====================================================================
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  head(s, "References");

  const refs = [
    "[1]   M. Besta, N. Blach, A. Kubicek, et al., \"Graph of Thoughts: Solving elaborate problems with large language models,\" Proc. AAAI Conf. Artif. Intell., vol. 38, 2024, arXiv:2308.09687.",
    "[2]   S. Yao, D. Yu, J. Zhao, et al., \"Tree of Thoughts: Deliberate problem solving with large language models,\" Adv. Neural Inf. Process. Syst. (NeurIPS), 2023, arXiv:2305.10601.",
    "[3]   J. Wei, X. Wang, D. Schuurmans, et al., \"Chain-of-thought prompting elicits reasoning in large language models,\" NeurIPS, 2022, arXiv:2201.11903.",
    "[4]   X. Wang, J. Wei, D. Schuurmans, et al., \"Self-consistency improves chain of thought reasoning in language models,\" ICLR, 2023, arXiv:2203.11171.",
    "[5]   Z. Li, J. Zhong, Z. Zheng, et al., \"Making slow thinking faster: Compressing LLM chain-of-thought via step entropy,\" ICLR, 2026, arXiv:2508.03346.",
    "[6]   W.-L. Chen, L. Peng, T. Tan, et al., \"Think deep, not just long: Measuring LLM reasoning effort via deep-thinking tokens,\" ICML, 2026, arXiv:2602.13517.",
    "[7]   OpenAI, \"gpt-oss-120b and gpt-oss-20b model card,\" 2025, arXiv:2508.10925.",
    "[8]   DeepSeek-AI, \"DeepSeek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning,\" 2025, arXiv:2501.12948.",
    "[9]   S. Xu, W. Xie, L. Zhao, and P. He, \"Chain of Draft: Thinking faster by writing less,\" 2025, arXiv:2502.18600.",
    "[10] H. Xia, Y. Li, C. T. Leong, et al., \"TokenSkip: Controllable chain-of-thought compression in LLMs,\" 2025, arXiv:2502.12067.",
    "[11] A. Loukas, \"Graph reduction with spectral and cut guarantees,\" J. Mach. Learn. Res., vol. 20, no. 116, 2019.",
    "[12] W. Kwon, Z. Li, S. Zhuang, et al., \"Efficient memory management for large language model serving with PagedAttention,\" Proc. ACM SOSP, 2023, arXiv:2309.06180.",
  ];
  s.addText(refs.map((t, i) => ({ text: t,
      options: { breakLine: i !== refs.length - 1 } })),
    { x: 0.78, y: 1.4, w: 11.8, h: 5.0, isTextBox: true, fontFace: F,
      fontSize: 10.5, color: INK, margin: 0, paraSpaceAfter: 5,
      lineSpacingMultiple: 1.02 });

  s.addNotes("Items 1 to 4 are the reasoning-structure lineage replicated in Part I. Items 5 to 7 are the three papers evaluated after the mid-term. Items 9 to 12 are the chain-compression methods, graph-reduction theory and serving infrastructure.");
}

// =====================================================================
// 16  Thank you
// =====================================================================
{
  const s = pres.addSlide();
  s.background = { color: WHITE };
  corner(s);
  brand(s, true);
  s.addShape(pres.ShapeType.roundRect, { x: 0.75, y: 1.5, w: 11.8, h: 4.2,
    rectRadius: 0.05, fill: { color: WHITE }, line: { color: INK, width: 1.2 } });
  s.addText("Thank You", { x: 1.3, y: 2.6, w: 10.7, h: 0.95, isTextBox: true,
    fontFace: F, fontSize: 42, bold: true, color: PLUM, align: "center", margin: 0 });
  s.addText("github.com/TREX4096/Graph_of_Thought", { x: 1.3, y: 3.72, w: 10.7, h: 0.38,
    isTextBox: true, fontFace: F, fontSize: 14, color: MUTE, align: "center", margin: 0 });
  s.addText("Prasoon Raj (2023EE10708)   |   Nikhil Bansal (2023EE10787)",
    { x: 1.3, y: 4.42, w: 10.7, h: 0.32, isTextBox: true, fontFace: F,
      fontSize: 12, color: INK, align: "center", margin: 0 });
  s.addNotes("Questions.");
}

// ---------------------------------------------------------------------
const out = process.argv[2] || path.resolve(__dirname, "Graph_of_Thoughts_EndTerm.pptx");
pres.writeFile({ fileName: out }).then(f => console.log("wrote", f, "- 16 slides"));
