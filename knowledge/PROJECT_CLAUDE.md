# PROJECT_CLAUDE — working with this user on this project

> Distilled from the Claude Chat history 2026-09-14 → 2026-11-23.
> Read this before the first substantive action in a new session.

---

## 1. How the user works

**Terse to the point of telegraphic.** Real messages, verbatim:
`check`, `check'`, `re run then`, `fix scorer`, `and check rsult`, `hey try to fix`,
`yes audit failures`, `explain next slide`.

They are not being curt — they expect you to hold the context and act. A message
of one word is a full instruction. Do not ask them to restate it.

**They expect you to act, not to propose.** Asking "shall I?" on something
obviously in-scope wastes a turn. When the next step is clear, do it and report.
Reserve questions for genuine forks (framing a negative result, destructive
operations, anything touching other people's jobs on the shared GPU).

**They interrupt mid-turn and redirect.** Several times a new instruction arrived
while tools were still running (`also increase font size`, `i will do it myself`,
`use monstreat in ppt`). Absorb it and carry on; do not restart.

**They work in bursts with long gaps.** Sep 14–26, then Oct 17–19, then Nov 16–23.
Re-check the server and `git log` at the start of every session — a month of
their own work may have happened without you.

**They are learning the material as the project goes.** Early on they asked what
a token is, what CoT is, how the frameworks differ. By November they were
running a 20B model across three reasoning-effort levels and building a
best-of-n pipeline. **Do not pitch explanations at the level of the last
session you remember.**

---

## 2. Explanation style that worked

- **Lead with the answer**, then the evidence. They skim first, read second.
- **Tables over prose** for anything comparative.
- **Concrete numbers, always.** "7,910 tokens vs 520" lands; "much more
  expensive" does not.
- **Bold the single sentence that must survive** the slide or the message.
- When they ask *"explain X"*, they usually want **a script they can say out
  loud**, not a description. The speaker-notes work (slides 2–9) was exactly
  this, and they asked for more of it.
- Flag the question they will be asked next and answer it pre-emptively — this
  was repeatedly valued ("IF ASKED:" blocks in the deck notes).

---

## 3. Standing corrections they have issued

| They said | Standing rule |
|---|---|
| `use monstreat in ppt` → then `use monstreat only plsss` | **Montserrat everywhere** in the deck. Repeating a request means the first attempt was partial. |
| `and bullet and word space is too much reduce it` | Tight typography. Bullet indent 10pt, `paraSpaceAfter` 4. |
| `increase font size` | They read slides at a distance. Bias type **up**; check headroom before refusing. |
| `use a format like this which looks like academia` (+ a reference deck) | Follow the departmental template, **even where it conflicts with generic design advice** (e.g. the title rule-and-dots motif). |
| `use department of electrical engineering logo iit delhi` | Logo on every slide. Auto-detect so a build never breaks. |
| `i dont think there is a problem just let me know how to run on the server` | When they want commands, **give commands**. Diagnosis they did not ask for is noise. |
| `i will do it myself` | Accept it immediately. Hand over cleanly, stop offering. |
| `why dont u do it urself` + credentials | They want autonomy. Take it where you safely can — but see §5. |

---

## 4. Things that went wrong and must not repeat

**Never claim state you have not checked.** Three separate failures:
- "there is no dataset to download" — the authors ship CSVs
- "R1-Distill is already cached" — it was 39 MB of config, not 15 GB of weights
- "GoT compression has never been attempted" — a 20-page handbook existed and
  E8A had run

Rule: **`du -sh` not `ls`; check the server and untracked files before
summarising project state.**

**Distrust results that flatter the hypothesis.** Twice a favourable number was
our own bug — the ToT baseline (Bug 6) and the `substring` audit rule (B-4).
Both would have been published. When a result helps you, audit it harder.

**Never let them present a refutation on a shaky harness.** The entropy work was
one step from "we refuted an ICLR 2026 paper" when the real cause was our own
stage-3 protocol. The tell was a **19-point-low baseline** and **three controls
collapsing identically**.

**Say when an estimate was wrong.** The "+8" prediction landed at +1.0. State the
correction plainly and move on — no hedging, no re-litigating.

**Avoid heredocs through SSH.** Escapes mangle (`\\n`, `\f`, `$VAR`, nested
quotes) — this bit at least five times. **Write the file locally → `scp` → run.**

---

## 5. Security — a recurring tension

They pasted an SSH password into chat, then put both passwords in `.env` and
pointed you at them. They have **not rotated** either, despite being told on
2026-09-25 and again on 2026-10-17 — and the repo is **public** with the values
still in git history.

How to handle it:
- Say it **once per session**, briefly, with the specific command (`passwd`).
- Do not moralise or repeat within a session.
- **Do not use the passwords.** Key auth works (`~/.ssh/btp_server`, via WSL).
- When checking whether they rotated, compare **by hash** and print only a
  boolean — never echo the value.

---

## 6. Operating conventions for this project

- **Drive the server through WSL:**
  `wsl.exe -e bash -lc 'ssh -i ~/.ssh/btp_server subhanu@10.208.67.120 "<cmd>"'`
- **No job scheduler.** tmux or `run_direct.sh --bg`.
- **Conda is not on PATH** over non-interactive SSH. Search known bases.
- **Two envs:** `GOTComp-cu121` (vLLM 0.7.3, GoT work) and
  `/DATA/subhanu/environments/gptoss-vllm011` (vLLM 0.11.0, gpt-oss work).
  **Do not mix.**
- **Shared GPUs.** `nvidia-smi` first, pin `CUDA_VISIBLE_DEVICES`, lower
  `--gpu-memory-utilization` to leave others headroom. Never kill another PID.
- **Proxy drops constantly.** Ship commits as a **git bundle** over SSH when it
  is down; set `HF_HUB_OFFLINE=1` during GPU runs.
- **Verify before burning GPU time.** Free mock run first; assert the model
  loads, `import got` works, weights exist.
- **Always run controls.** `high` and `random` alongside `low`; structural
  checks alongside quality ones. A result without a control is not a result.
- Commit messages: explain *why*, name the measured effect, and end with the
  attribution line the harness specifies.

---

## 7. Project-specific vocabulary (use these exact terms)

| Term | Meaning |
|---|---|
| **GoO** | Graph of Operations — static plan, vertices are operations |
| **GRS** | Graph Reasoning State — dynamic, vertices are thoughts |
| **volume** | prior thoughts with a causal path to the final answer |
| **latency** | hops to the final thought = sequential model calls |
| **error-scope** | the paper's X+Y (sorting) / X1+X2+Xd (set intersection) metric |
| **Contract(Ti,Tj)** | CoarseGoT's new operation — *remove a redundant distinction* |
| **Aggregate** | GoT's existing operation — *combine complementary information* |
| **κ_q** | realised graph contraction ratio; an **output**, never a setting |
| **E8A** | native reasoning-length experiment (the gpt-oss-20b effort sweep) |
| **Think@n** | the best cost/accuracy method in the BoN study |

Do not blur `Contract` and `Aggregate` — the distinction is the contribution.

---

## 8. Quick-start for a new instance

```bash
cd D:/SEM7/BTP
git log --oneline -5
git status --short

# server
wsl.exe -e bash -lc 'ssh -i ~/.ssh/btp_server subhanu@10.208.67.120 \
  "cd ~/GOT_Compression/IITD_GOT/Prasoon/Graph_of_Thought && \
   git log --oneline -3 && ls -dt results/*/ | tail -5 && \
   nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader"'

pytest -q    # expect 60 passed
```

Then read, in order: `CoarseGoT.pdf` → `PLAN.md` → `knowledge/NEXT_STEPS.md`.
