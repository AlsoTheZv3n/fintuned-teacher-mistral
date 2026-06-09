"""Qualitaets-Eval: feste deutsche Lehrer-Prompts durch das Modell jagen + Heuristiken + Report.

Misst automatisch grobe Indikatoren (Sprache de/en, Degeneration/Wiederholung, Laenge, Stop).
Echte "Lehrer-Qualitaet" braucht menschliche Bewertung (-> chat_ui.py); dies faengt die
offensichtlichen Failure-Modes ab und macht Fortschritt zwischen Trainings vergleichbar.

    uv run python eval_model.py                     # Modell 'lehrer' via Ollama
    uv run python eval_model.py --model lehrer --num-predict 350

Ergebnis: eval_results/<zeit>.md (lesbarer Report) + .jsonl (roh).
"""
import json, os, re, time, argparse, datetime, urllib.request
from collections import Counter

PROMPTS = [
    ("Mathematik",  "Erklaere den Satz des Pythagoras fuer die 8. Klasse mit einem Beispiel."),
    ("Mathematik",  "Wie loest man die Gleichung 3x + 5 = 20? Erklaere Schritt fuer Schritt."),
    ("Bruchrechnen","Wie addiert man 1/2 und 1/3? Erklaere es einfach."),
    ("Physik",      "Was ist Photosynthese? Erklaere es fuer die 7. Klasse."),
    ("Chemie",      "Was ist der Unterschied zwischen einem Atom und einem Molekuel?"),
    ("Biologie",    "Erklaere den Wasserkreislauf einfach und verstaendlich."),
    ("Deutsch",     "Was ist der Unterschied zwischen Dativ und Akkusativ? Gib Beispiele."),
    ("Geschichte",  "Erklaere kurz, was die Franzoesische Revolution war."),
    ("Geographie",  "Warum gibt es Jahreszeiten? Erklaere es einem Kind."),
    ("Textaufgabe", "Ein Zug faehrt 60 km/h. Wie weit kommt er in 2,5 Stunden? Rechne vor."),
    ("Paedagogik",  "Ich verstehe Prozentrechnung nicht. Kannst du mir helfen?"),
    ("Didaktik",    "Erklaere Bruchrechnen und pruefe am Ende, ob ich es verstanden habe."),
]

GER = set("der die das und ist sind ein eine fuer mit nicht du wir man auf von zu im am dem den "
          "also wenn dann weil zum zur wie was wird haben kannst dich dir ich sich oder aber".split())
ENG = set("the is are and of to a an you we they it for with not this that as on in be have can "
          "will your our how what why does name number group atoms molecule answer correct".split())


def heuristics(text):
    words = re.findall(r"\w+", text.lower())
    n = max(1, len(words))
    g = sum(1 for w in words if w in GER)
    e = sum(1 for w in words if w in ENG)
    lang = "de" if g > e else ("en" if e > g else "?")
    toks = text.split()
    rep = max(Counter(toks).values()) / len(toks) if len(toks) > 8 else 0.0
    duzt = bool(re.search(r"\b(du|dir|dein|dich|deine|deinem|deinen|deiner)\b", text.lower()))
    closing_q = text.rstrip().endswith("?")
    return {"lang": lang, "de_hits": g, "en_hits": e,
            "max_token_share": round(rep, 2), "degenerate": rep > 0.22,
            "len_chars": len(text), "duzt": duzt, "closing_q": closing_q}


HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")  # fuer Serving: ...:11435
SYSTEM = ("Du bist ein geduldiger, freundlicher Lehrer. Antworte auf Deutsch und duze "
          "die Lernenden (sage 'du', nicht 'Sie'). Erklaere klar und Schritt fuer Schritt "
          "und gib bei Aufgaben ein konkretes, vorgerechnetes Beispiel. Frage am Ende kurz "
          "nach, ob es verstanden wurde.")

def ask(model, prompt, num_predict):
    payload = {"model": model, "messages": [{"role": "system", "content": SYSTEM},
                                            {"role": "user", "content": prompt}],
               "stream": False, "options": {"temperature": 0.15, "num_predict": num_predict}}
    req = urllib.request.Request(HOST + "/api/chat",
                                 data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read().decode("utf-8"))
    return resp.get("message", {}).get("content", ""), resp.get("done_reason"), int((time.time() - t0) * 1000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="lehrer")
    ap.add_argument("--num-predict", type=int, default=350)
    args = ap.parse_args()

    os.makedirs("eval_results", exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    rows = []
    print(f"Eval Modell '{args.model}' ({len(PROMPTS)} Prompts) ...")
    for subj, p in PROMPTS:
        try:
            ans, dr, dur = ask(args.model, p, args.num_predict)
        except Exception as e:
            ans, dr, dur = f"[Fehler: {e}]", "error", 0
        h = heuristics(ans)
        rows.append({"subject": subj, "prompt": p, "answer": ans,
                     "done_reason": dr, "duration_ms": dur, **h})
        ok = h["lang"] == "de" and not h["degenerate"] and h["len_chars"] > 20 and dr != "error"
        print(f"  [{'OK ' if ok else 'PRUEFEN'}] {subj:12s} lang={h['lang']} duzt={h['duzt']} schlussfrage={h['closing_q']} degen={h['degenerate']}")

    de = sum(1 for r in rows if r["lang"] == "de")
    deg = sum(1 for r in rows if r["degenerate"])
    duz = sum(1 for r in rows if r["duzt"])
    clq = sum(1 for r in rows if r["closing_q"])
    jpath, mpath = f"eval_results/{stamp}.jsonl", f"eval_results/{stamp}.md"
    with open(jpath, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(mpath, "w", encoding="utf-8") as f:
        f.write(f"# Eval '{args.model}' — {stamp}\n\n")
        f.write(f"**Deutsch: {de}/{len(rows)} · Duzt: {duz}/{len(rows)} · "
                f"Schluss-Rueckfrage: {clq}/{len(rows)} · Degeneriert: {deg}/{len(rows)}**\n\n")
        for r in rows:
            f.write(f"## {r['subject']}: {r['prompt']}\n\n")
            f.write(f"`lang={r['lang']} · duzt={r['duzt']} · schlussfrage={r['closing_q']} · "
                    f"degenerate={r['degenerate']} · done={r['done_reason']} · {r['duration_ms']}ms`\n\n")
            f.write("> " + (r["answer"] or "").replace("\n", "\n> ") + "\n\n")
    print(f"\nReport: {mpath}")
    print(f"Zusammenfassung: Deutsch {de}/{len(rows)}, degeneriert {deg}/{len(rows)}")


if __name__ == "__main__":
    main()
