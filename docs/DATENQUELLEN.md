# Trainingsdaten-Quellen

Dieses Lehrer-Modell wird mit **deutschsprachigen** Instruktions-/Erklär-Daten plus etwas
Mathe-Reasoning feinjustiert. Die Adapter-Schicht im Notebook (Abschnitt 5) überführt jede
Quelle in ein einheitliches Chat-Format (`system` / `user` / `assistant`).

> ℹ️ **v2-Datenmix (deutsch-zuerst).** In v1 dominierten **englische** Quiz-Daten (SciQ/GSM8K) →
> das Modell wurde englischlastig und im Chat schwach (regurgitierter „molecule"-Content).
> v2 stellt **native deutsche** Instruktionsdaten nach vorne und nimmt **SciQ aus dem Default**
> (englisch + CC-BY-NC).

---

## Überblick (Default-Mix v2)

| Quelle | HF-Pfad | Lizenz | Kommerziell? | Sprache | Inhalt | Cap |
|---|---|---|---|---|---|---|
| **alpaca_de** | [`FreedomIntelligence/alpaca-gpt4-deutsch`](https://huggingface.co/datasets/FreedomIntelligence/alpaca-gpt4-deutsch) | Apache-2.0¹ | ⚠️ GPT-4-ToS¹ | **DE** | Instruktions-Antwort-Paare (GPT-4) | 5.000 |
| **evol_de** | [`FreedomIntelligence/evol-instruct-deutsch`](https://huggingface.co/datasets/FreedomIntelligence/evol-instruct-deutsch) | unklar¹ | ⚠️ prüfen¹ | **DE** | komplexere Erklär-Instruktionen | 5.000 |
| **gsm8k** | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) (`main`) | MIT | ✅ Ja | EN | Mathe, Schritt-für-Schritt | 5.000 |
| **exams_de** | [`mhardalov/exams`](https://huggingface.co/datasets/mhardalov/exams) (`multilingual`) | CC-BY-SA-4.0 | ⚠️ ShareAlike | **DE** | MC-Schulprüfungen | ~577 |
| ~~sciq~~ *(optional)* | [`allenai/sciq`](https://huggingface.co/datasets/allenai/sciq) | CC-BY-NC-3.0 | ❌ **Nein** | EN | MC-Wissenschaft + Erklärung | — *(raus)* |

¹ **LLM-generierte deutsche Daten:** GPT-4-Outputs unterliegen den OpenAI-Nutzungsbedingungen
(Modell-Wettbewerbsklausel) — unabhängig vom Apache-2.0-Label. Bei `evol_de` ist die Lizenz auf
der Datensatzkarte nicht klar ausgewiesen. Für private/Lern-Nutzung unkritisch; vor kommerzieller
Nutzung prüfen. (Die Skript-Variante `deepset/germanquad` ließ sich mit `datasets>=4` nicht laden
und ist daher nicht im Mix.)

> 📝 **EXAMS:** über die Parquet-Variante [`mhardalov/exams`](https://huggingface.co/datasets/mhardalov/exams)
> geladen (kein `trust_remote_code`; der alte `exams`-Skript-Loader bricht mit `datasets>=4`).
> Die Detail-Abschnitte unten (SciQ/GSM8K/EXAMS) bleiben als Referenz — **SciQ ist jetzt optional**
> und nicht im Default-`datasets`-Tupel.

---

## 1. SciQ — `allenai/sciq`

- **Was:** Crowdsourced Multiple-Choice-Fragen aus den Naturwissenschaften (Physik, Chemie,
  Biologie u. a.), je 4 Antwortoptionen. Für die Mehrheit der Fragen existiert ein zusätzlicher
  Belegabsatz (`support`) mit einer **Erklärung** zur richtigen Antwort.
- **Herkunft:** Welbl, Liu, Gardner (2017), *Crowdsourcing Multiple Choice Science Questions*,
  Allen Institute for AI (AI2). arXiv:[1707.06209](https://arxiv.org/abs/1707.06209).
- **Umfang:** 13.679 gesamt (train 11.679 / val 1.000 / test 1.000). Das Notebook filtert auf
  Beispiele **mit** nicht-leerem `support`-Feld → grob ~10–11k nutzbare Lehrer-Beispiele.
- **Lizenz:** **CC-BY-NC-3.0** — Namensnennung **und NonCommercial**.
- **Eignung als „Lehrer":** Mittel–hoch. Das `support`-Feld liefert echte fachliche
  Erklärungstexte (kein reines Quiz) und passt gut ins Format „Frage → Erklärung + Antwort".
- **Caveats:**
  - 🚫 **NonCommercial** — der größte Lizenz-Fallstrick dieses Projekts (siehe unten).
  - 🌐 **Nur Englisch.** Ohne Übersetzung zieht es ein deutsches Lehrer-Modell sprachlich
    Richtung Englisch.
  - ✅ Kein `trust_remote_code` nötig (Parquet). Datenschutz unkritisch (Lehrbuchstoff).

## 2. GSM8K — `openai/gsm8k` (Config `main`)

- **Was:** Grundschul-/Mittelstufen-Mathe-Textaufgaben mit **Schritt-für-Schritt-Lösungen**
  in natürlicher Sprache (2–8 Rechenschritte), Rechen-Annotationen `<<…>>`, finale Antwort
  nach `####`. Config `socratic` enthält zusätzlich sokratische Zwischenfragen.
- **Herkunft:** Cobbe et al. (2021), *Training Verifiers to Solve Math Word Problems*, OpenAI.
  arXiv:[2110.14168](https://arxiv.org/abs/2110.14168).
- **Umfang:** 8.792 gesamt (train 7.473 / test 1.319). Das Notebook nutzt `main`/`train` → 7.473.
- **Lizenz:** **MIT** — kommerzielle Nutzung und Weitergabe erlaubt (nur Copyright-Hinweis).
- **Eignung als „Lehrer":** Hoch. Die Lösungen sind explizit herleitend in Prosa — genau das
  erwünschte Lehrer-Verhalten. Passt besonders zur **Reasoning-Variante** von Ministral-3.
- **Caveats:**
  - 🌐 **Nur Englisch.** Das Schritt-für-Schritt-Format überträgt sich aber gut auf Deutsch
    (ideal zum Übersetzen). Deckt nur Mathe ab, keine Geistes-/Naturwissenschaften.
  - ✅ Kein `trust_remote_code` nötig (Parquet). Lizenz unproblematisch.

## 3. EXAMS — `mhardalov/exams` (Config `multilingual`)

- **Was:** Multiple-Choice-Fragen aus echten staatlichen Abitur-/High-School-Prüfungen,
  24 Schulfächer, 16 Sprachen **inkl. Deutsch**. Optional ein Wikipedia-Belegabsatz (`para`).
  **Keine** ausformulierten Erklärungen — nur Frage + Optionen + korrekte Antwort.
- **Herkunft:** Hardalov, Mihaylov, Zlatkova, Dinkov, Koychev, Nakov (2020), *EXAMS: A
  Multi-Subject High School Examinations Dataset for Cross-Lingual and Multilingual Question
  Answering*, EMNLP 2020. arXiv:[2011.03080](https://arxiv.org/abs/2011.03080).
- **Umfang:** Multilingual ~24.143 Fragen gesamt. **Deutscher Anteil sehr klein: ~577 Fragen**
  (5 Fächer: Physik, Chemie, Deutsch, Wirtschaft, Tourismus). Nach `language == "German"`
  bleiben nur einige hundert Beispiele.
- **Lizenz:** **CC-BY-SA-4.0** — Namensnennung **und ShareAlike (Copyleft)**.
- **Eignung als „Lehrer":** Niedrig–mittel. Einzige Quelle mit **nativem deutschem** Schulstoff,
  aber winzig und reine Multiple-Choice **ohne Erklärung** → lehrt eher Quiz-Verhalten
  („antworte mit Buchstabe") als erklärendes Unterrichten. Wert v. a. als kleiner deutscher
  Schulfach-Anker.
- **Caveats:**
  - ⚠️ **ShareAlike/Attribution-Pflicht:** abgeleitete Datensätze müssen unter gleicher Lizenz
    stehen, Namensnennung ist Pflicht.
  - 🛠️ **Loader:** Der ursprüngliche `load_dataset("exams", …, trust_remote_code=True)`-Aufruf
    bricht mit `datasets>=4`. → `mhardalov/exams` (Parquet) verwenden.

---

## Lizenz-Konsequenzen fürs Modell

Die Datensatz-Lizenzen „färben" auf das trainierte Modell ab — getrennt von der
[MIT-Lizenz](../LICENSE) des Pipeline-Codes:

| Bedingung | Auswirkung |
|---|---|
| **SciQ = CC-BY-NC** | ❌ Das resultierende Modell ist **nicht kommerziell** nutzbar/verbreitbar, solange SciQ im Trainingsmix ist. |
| **EXAMS = CC-BY-SA** | ⚠️ Attribution Pflicht; ShareAlike betrifft v. a. abgeleitete **Datensätze** (Modellgewichte sind juristische Grauzone). |
| **GSM8K = MIT** | ✅ Unkritisch. |

**Wenn du das Modell kommerziell nutzen willst:** SciQ aus `cfg.datasets` entfernen (oder durch
eine permissiv lizenzierte, idealerweise deutsche Quelle ersetzen) und EXAMS-Attribution
beibehalten.

> Dies ist eine technische Einordnung, **keine Rechtsberatung.** Prüfe die Originallizenzen für
> deinen konkreten Anwendungsfall.

---

## Sprach-Hinweis (ehrlich)

Zwei der drei Quellen (SciQ, GSM8K) sind **englisch**, der deutsche EXAMS-Anteil ist **winzig
und ohne Erklärungen**. Für ein wirklich deutschsprachiges, *erklärendes* Lehrer-Modell ist der
aktuelle Mix nur ein **lauffähiger Startpunkt** (stellt sicher, dass die Pipeline beim ersten
„Run all" durchläuft). Ohne Übersetzung driftet das Modell sprachlich Richtung Englisch.

**Empfehlung:** native deutsche Erklär-/Tutor-Daten ergänzen (eigene ITS-Dialoge oder eine der
folgenden Quellen) und in `cfg.datasets` **voranstellen**.

---

## Empfohlene native deutsche Ergänzungen

| Quelle | Lizenz | Inhalt / Eignung |
|---|---|---|
| [`deepset/germanquad`](https://huggingface.co/datasets/deepset/germanquad) | CC-BY-4.0 (kommerziell ✅) | 13.722 menschlich annotierte deutsche QA-Paare (extraktiv, aus dt. Wikipedia). Guter deutscher QA-Anker; liefert aber keine ausformulierten Erklärungen. arXiv:2104.12741 |
| [`FreedomIntelligence/alpaca-gpt4-deutsch`](https://huggingface.co/datasets/FreedomIntelligence/alpaca-gpt4-deutsch) | Apache-2.0¹ | ~50k deutsche Instruction-Antwort-Paare (GPT-4-generiert). Breite deutsche Erklär-Daten. |
| [`FreedomIntelligence/evol-instruct-deutsch`](https://huggingface.co/datasets/FreedomIntelligence/evol-instruct-deutsch) | unklar¹ | ~59k deutsche Evol-Instruct-Aufgaben mit ausführlichen Antworten — lehrer-näher als reines QA. |

¹ **Vorsicht:** GPT-4-generierte Daten unterliegen den OpenAI-Nutzungsbedingungen (Modell-
Wettbewerbsklausel) — unabhängig vom Apache-2.0-Label. Bei `evol-instruct-deutsch` ist die
Lizenz auf der Karte nicht klar ausgewiesen; vor (kommerzieller) Nutzung prüfen.

---

## Zitate (BibTeX)

```bibtex
@inproceedings{welbl2017sciq,
  title     = {Crowdsourcing Multiple Choice Science Questions},
  author    = {Welbl, Johannes and Liu, Nelson F. and Gardner, Matt},
  booktitle = {Proceedings of the 3rd Workshop on Noisy User-generated Text},
  year      = {2017},
  eprint    = {1707.06209},
  archivePrefix = {arXiv}
}

@article{cobbe2021gsm8k,
  title   = {Training Verifiers to Solve Math Word Problems},
  author  = {Cobbe, Karl and Kosaraju, Vineet and Bavarian, Mohammad and others},
  journal = {arXiv preprint arXiv:2110.14168},
  year    = {2021}
}

@inproceedings{hardalov2020exams,
  title     = {EXAMS: A Multi-Subject High School Examinations Dataset for Cross-Lingual and Multilingual Question Answering},
  author    = {Hardalov, Momchil and Mihaylov, Todor and Zlatkova, Dimitrina and Dinkov, Yoan and Koychev, Ivan and Nakov, Preslav},
  booktitle = {Proceedings of EMNLP 2020},
  year      = {2020},
  eprint    = {2011.03080},
  archivePrefix = {arXiv}
}
```
