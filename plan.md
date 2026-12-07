# Projektplan: Låter vinnare och förlorare olika?

**Kurs:** 732A81/TDDE16 Text Mining, HT2026 (LiU), individuellt projekt
**Arbetstitel:** *Låter vinnare och förlorare olika? Att förutsäga utgången av NHL-slutspelsserier från intervjuer med spelare och tränare*
**Deadline:** projektrapport vecka 3 (jan 2027). Plan skriven 2026-12-07 (vecka 50).

---

## 1. Forskningsfrågor

- **RQ1 (beskrivande):** Skiljer sig spelares och tränares språk efter vinster respektive förluster i NHL-slutspelet? Mät sentiment, pronomen ("vi" jämfört med "jag"), garderingsord och osäkerhet, ansvarsord och svarslängd.
- **RQ2 (prediktiv, kärnfrågan):** Kan språket i intervjuerna efter match 1–3 i en serie förutsäga vem som vinner serien, **utöver** det man redan vet från ställningen (och eventuellt seedning)?
- **RQ3 (tolkning):** Vilka ord och språkliga drag driver förutsägelserna (log-odds, LIME/SHAP, koefficienter)?
- *Möjlig utbyggnad:* jämför med NCAA Frozen Four (finns på ASAP till 2026) eller över tid (1997–2019).

**Hypotes:** Språket speglar till stor del resultat som redan hänt. Det intressanta är om det finns *extra* signal, t.ex. att lag som förlorar serien uttrycker mer osäkerhet redan när ställningen är jämn. Ett nollresultat (ingen extra signal) är också godkänt och intressant.

## 2. Relation till tidigare kursprojekt

HT2025-projektet *"Linguistic Fingerprints on the Ice"* klassificerade **tränare jämfört med spelare** i Stanley Cup-finalintervjuer 1997–2019 (troligen från ASAP Sports, 2 096 transkript, 92 % accuracy, LIME och log-odds).

Skillnader i det här projektet:
- målvariabeln är **resultat** (vinst/förlust, seriens vinnare), inte roll
- en **tidsdimension** (utvecklingen genom serien)
- en **kontroll för icke-språkliga faktorer** (ställningen i serien)
- fler serier (även konferensfinaler)

Nämn det tidigare projektet kort i rapporten. Kickoff-bilderna säger uttryckligen att det är okej att arbeta på samma ämne. Pitcha idén för läraren (Marcel Bollmann) på ett handledningsmöte eller via mejl.

## 3. Data

### 3.1 Transkript: ASAP Sports
- Hockey-kategorin: `https://www.asapsports.com/showcat.php?id=5`
- Hierarki (bekräftad):
  - år: `show_year.php?category=5&year=YYYY`
  - event: `show_events.php?event_id=…&category=5&year=YYYY`
  - datum: `show_event.php?category=5&date=YYYY-M-D&title=…`
  - intervju: `show_interview.php?id=…`
- Format: vanlig HTML, fullständiga ordagranna transkript av presskonferenser. Journalistfrågor börjar med `Q.`, talarnamn står i versaler (t.ex. `JON COOPER:`). Det betyder att talarna redan är uppdelade.
- Bekräftade NHL-event för 2015: *Stanley Cup Finals, Eastern och Western Conference Finals*, NHL Draft, All-Star, Winter Classic, Stadium Series.
- **Täckning (inventerad 2026-12-07):** NHL-slutspel finns för **1997–2019**. 2005 saknas (lockout) och 2008 saknas helt på ASAP. Från 2020 finns bara NCAA. Bara Stanley Cup-final och konferensfinaler täcks, inga tidigare rundor. Konferensfinaler saknas för 1998–2000 och 2019. 2016 års östra konferensfinal är uppdelad på två event (`LIGHTNING v PENGUINS` / `LIGHTNINGS v PENGUINS`), och 1998 har ett extra event `NHL STANLEY CUP`. Det blir totalt **~54 serier**.
- **Intervjusidans huvud** innehåller event, datum, talare, ort + matchnummer (`TAMPA, FLORIDA: Game One`) och resultat (`Chicago – 2 / Tampa Bay – 1`). Det betyder att matchnummer och resultat kan tolkas direkt ur transkripten, och att externa resultat främst behövs för kontroll och för baslinjen. Datumsidan listar talarnamnen per intervju. Sidorna är UTF-8. Sidmallen innehåller utfyllnadstext i en HTML-kommentar, som parsern måste ta bort.
- Ingen robots.txt (404) och inga användarvillkor hittade. Crawla ändå långsamt (≥ 1–2 s mellan anropen), cacha rå HTML lokalt, crawla aldrig om i onödan och sprid inte datan vidare. Nämn det i rapportens dataavsnitt.

### 3.2 Matchresultat och serier
- Matchdatum, resultat, hemmalag och ställning per serie.
- Källor: NHL:s öppna statistik-API (`api-web.nhle.com`) eller Hockey-Reference (tabeller per slutspelsår). Wikipedia-artiklarna om varje slutspel är ett alternativ.
- Koppla varje transkript till **lag**, **match (datum)** och **resultat i den matchen**. Transkript ligger normalt dagen efter eller samma kväll. Hantera intervjuer *före* match (t.ex. media day eller morning skate) separat.

### 3.3 Att koppla talare till lag
- Talarnamn behöver kopplas till ett lag, t.ex. via:
  1. eventets titel (`… : BLACKHAWKS v LIGHTNING`) plus att avgöra vilket lag talaren tillhör
  2. ASAP:s spelarsidor (`show_player.php`)
  3. laguppställningar från NHL-API:t eller Hockey-Reference
- Märk varje talare som **spelare** eller **tränare** (tränarna är få och kan listas manuellt).

### 3.4 Förväntad datamängd (uppskatta i första steget)
Grovt: cirka 3 serier per år (två konferensfinaler och en final) × cirka 20 år ≈ **60 serier**, med många transkript per serie. Antalet *serier* begränsar RQ2. Antalet *transkript* räcker gott för RQ1 och RQ3.

## 4. Metod

### 4.1 Förbehandling
- Tolka HTML → dela upp i talarturer (`NAMN:` jämfört med `Q.`) → behåll **bara svaren**, men spara frågorna för kontext och eventuell analys.
- Ta bort ASAP-boilerplate ("FastScripts Transcript by ASAP Sports" o.d.).
- Tokenisering och lemmatisering med spaCy (`en_core_web_md` finns redan i lab-miljön).
- Analysenhet: talartur, intervju och lag–match (aggregerat).

### 4.2 Språkliga features (tolkningsbara)
- **Sentiment:** VADER som baslinje och en transformermodell (t.ex. `cardiffnlp/twitter-roberta-base-sentiment` eller liknande).
- **Pronomen:** andel "I/me/my" jämfört med "we/us/our".
- **Garderingsord och osäkerhet:** lexikon (t.ex. "maybe", "hopefully", "I think", "we'll see").
- **Säkerhet:** "definitely", "know", "will".
- **Negationer**, **framtids- jämfört med dåtidsfokus**, **ansvar och attribution** (lexikon eller egendefinierat).
- **Stil:** svarslängd, meningslängd, ordvariation (type-token ratio).
- **Embeddings:** Sentence-BERT för semantisk förändring över serien.

### 4.3 RQ1: beskrivande analys
- Jämför fördelningar efter vinst och förlust (Mann–Whitney eller permutationstest, effektstorlekar).
- Gärna **mixed-effects-regression** med talare och serie som slumpeffekter, eftersom samma personer förekommer många gånger.
- Log-odds-ratio (med informativ prior, Monroe et al. 2008) för de mest utmärkande orden efter vinst och förlust.

### 4.4 RQ2: prediktion
- **Enhet:** (serie, lag, efter match k) för k = 1, 2, 3. Målet är om laget vinner serien.
- **Jämför tre modeller:**
  1. **Bara kontext:** ställning i serien (t.ex. 2–1), hemmafördel/seedning. *Baslinjen att slå.*
  2. **Bara språk:** features från 4.2, och/eller TF-IDF + logistisk regression.
  3. **Kontext + språk.**
- Valfritt: finjusterad (Ro)BERTa eller en LLM med zero/few-shot som jämförelse.
- **Mått:** AUC, F1, log-loss. Litet n, så rapportera varians över folds.
- **Dela upp data rätt:** gruppera efter **serie** (samma serie får aldrig förekomma i både tränings- och testdata) och helst även efter tid (träna på äldre år, testa på nyare).

### 4.5 RQ3: tolkning
- Koefficienter för de tolkningsbara modellerna, SHAP/LIME för de mer komplexa.
- **Kvalitativ felanalys:** läs serier där modellen hade fel.

### 4.6 Utvärderingsfällor (från Lones, "How to avoid ML pitfalls")
- Läckage: intervjuer *efter* sista matchen i serien får inte användas för att förutsäga serien.
- Samma talare i träning och test: överväg att gruppera efter lag–säsong.
- Rapportera allt relativt baslinjen. "X fungerar bra" betyder inget utan jämförelse.
- Robusthet: varians över folds och seeds (krävs för A i *Interpretation*).

## 5. Kursens formella krav (sammanfattning)
- ACL-mallen, **3–6 sidor** innehåll (strikt), referenser obegränsat, bilagor räknas inte (rapporten ska vara fullständig utan dem).
- Abstract **≤ 200 ord**, ordentlig titel.
- **Länk till kodrepo** (GitHub eller LiU GitLab; om det är privat ska lärarna få läsrättighet).
- **Avsnitt om AI-användning** före referenserna.
- Lämnas in som en PDF i Lisam.
- Betygskriterier (E/C/A per kriterium): Problem & Scientific Context, Presentation, Experimental Setup, Soundness, Evaluation & Analysis, Interpretation & Conclusions.
  - C: specifik, besvarbar forskningsfråga, och "non-trivial effort", t.ex. att sätta ihop ett eget dataset (det här projektet uppfyller det).
  - A: flera kompletterande analyser, och robusthet som diskuteras och kvantifieras.
- Föreslagen rapportstruktur: Introduction, Background/Related work, Data, Method, Results, Analysis, Conclusion.
- Info: https://liu-nlp.ai/text-mining/project/

## 6. Tidsplan

Koden skrivs med hjälp av Claude, så kodtiden är inte flaskhalsen. Begränsningarna är tillgänglig data och 6-sidorsgränsen.

| Vecka | Steg |
|---|---|
| 50 | **All kod klar.** Inventering → nedladdning (i bakgrunden, långsamt och cachat) → tolkning av talarturer → matchresultat → koppling talare → lag → match → features → modeller för RQ1–RQ3. **Pitcha idén för läraren den här veckan** (innan designvalen för RQ2 låses). |
| 51 | Kör alla resultat. Pipelinen skapar alla tabeller och figurer med ett kommando (fasta seeds, varians över folds), så att inget behöver köras om under skrivandet. |
| 52–2 | Skriv rapporten under julen: Data, Method, Results, Analysis, Conclusion. |
| 2–3 | Korta till ≤ 6 sidor, abstract, AI-deklaration, kodlänk, korrekturläsning. **Lämna in** (vecka 3). |

## 7. Föreslagen repostruktur
```
nhl-playoff-language/
├── README.md
├── plan.md
├── pyproject.toml          # uv
├── data/
│   ├── raw/asap/           # cachad HTML (gitignore:ad)
│   ├── interim/            # tolkade turer (parquet/jsonl)
│   └── external/           # matchresultat, laguppställningar
├── src/
│   ├── crawl_asap.py       # år → event → intervju, med cache och throttling
│   ├── parse_transcripts.py
│   ├── fetch_results.py
│   ├── link_speakers.py
│   ├── features.py
│   └── models.py
├── notebooks/              # utforskning och figurer
└── report/                 # ACL-mallen (LaTeX)
```

## 8. Risker och åtgärder

| Risk | Åtgärd |
|---|---|
| ASAP täcker färre år eller rundor än väntat | Inventera först. Utöka till NCAA Frozen Four eller andra sporter på ASAP om det behövs. |
| För få serier för RQ2 (litet n) | Fokusera på RQ1 och RQ3 med statistisk analys; RQ2 som kompletterande analys med tydlig osäkerhet. Använd analysenheten lag–match (fler datapunkter). |
| Svårt att koppla talare till lag | Börja med tränare och kaptener; använd laguppställningar och eventens titlar; lämna osäkra fall utanför och rapportera hur många. |
| Språket speglar bara resultatet | Det är själva frågan: jämförelsen med en kontextbaslinje svarar på den. |
| Ojämn täckning över tid | Kontrollera för år och diskutera det som en begränsning. |

## 9. Lärdomar från den tidigare piloten (YouTube, avskedsidén)
Den första idén ("kan man ana att en tränare får sparken utifrån presskonferenserna?") testades med ett pilotskript (`project/pilot/pilot_fetch.py` i lab-repot):
- Boston Bruins lade upp ~40 tränarvideor på 8 veckor; St. Louis Blues blandar tränare och spelare i samma "Postgame Interviews"-video; Chicago gick inte att hitta.
- YouTube **spärrade IP-adressen** (`IpBlocked`) efter ~28 transkripthämtningar med `youtube-transcript-api`.
- Idén lades ner till förmån för ASAP Sports (ren text, talarna redan uppdelade, inga transkriberingsproblem). Idén kan vara en möjlig framtida utbyggnad.

## 10. Första konkreta steg i den nya sessionen
1. `uv init` i det nya repot. Beroenden: `requests`, `beautifulsoup4`, `pandas`, `spacy`, `scikit-learn`, `vaderSentiment`, `transformers`, `statsmodels`.
2. Skriv `src/crawl_asap.py`: för varje år 1992–2026 i kategori 5, lista event, filtrera på `NHL STANLEY CUP FINAL`, `CONFERENCE FINAL` (och ev. andra slutspelsrundor), spara rå HTML i `data/raw/asap/` och skriv en inventering (år, event, antal intervjuer).
3. Utifrån inventeringen: bekräfta tidsspannet och antalet serier, och justera omfånget.
4. Mejla eller boka ett möte med läraren och pitcha RQ1–RQ3.
