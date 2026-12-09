# Projektplan: Låter vinnare och förlorare olika?

**Kurs:** 732A81/TDDE16 Text Mining, HT2026 (LiU), individuellt projekt
**Arbetstitel:** *Låter vinnare och förlorare olika? Att förutsäga utgången av NHL-slutspelsserier från intervjuer med spelare och tränare*
**Deadline:** projektrapport vecka 3 (jan 2027). Plan skriven 2026-12-07 (vecka 50).

---

## 1. Forskningsfrågor

- **RQ1 (klassificering):** Går det att avgöra från en spelares eller tränares svar om laget vann eller förlorade matchen? Hur väl klarar sig olika metoder (Naive Bayes, TF-IDF + LR, embeddings, finjusterad BERT, zero-shot-LLM) jämfört med baslinjer?
- **RQ2 (prediktiv, kärnfrågan):** Kan språket i intervjuerna efter match k förutsäga vem som vinner nästa match och serien, **utöver** det man redan vet från ställningen?
- **RQ3 (tolkning):** Vad skiljer vinnarnas och förlorarnas språk åt, och hur förändras det genom serien? Undersöks med LDA över tid, TF-IDF-nyckelord, klustring och felanalys.
- *Möjlig utbyggnad:* jämför med NCAA Frozen Four (finns på ASAP till 2026).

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
- Görs som **entity linking (L3)**, se 4.1:
  - kunskapsbas: laguppställningar från NHL-API:t eller Hockey-Reference (och ev. ASAP:s spelarsidor `show_player.php`)
  - kontext: eventets titel (`… : BLACKHAWKS v LIGHTNING`) och vilka andra talare som finns i samma intervju
- Märk varje talare som **spelare** eller **tränare** (tränarna är få och kan listas manuellt).
- Rapportera hur stor andel som kopplades, och lämna osäkra fall utanför.

### 3.4 Förväntad datamängd (uppskatta i första steget)
Inventerat: **3 403 intervjuer i 56 event (~54 serier)**, 1997–2019. Antalet *serier* begränsar RQ2 på serienivå, så RQ2 använder också *nästa match* (flera hundra datapunkter). Antalet *intervjuer* räcker gott för RQ1 och RQ3.

## 4. Metod

Projektet är ett textmining-projekt, så kärnan bygger på teknikerna från kursens labbar (L1–L5). Det som inte kommer från labbarna är små tillägg.

```
skrapa → tolka → NER-maskning + entity linking (L3)
  → TF-IDF / Count / embeddings (L1, L4)
  → NB, LR, BERT, LLM mot Dummy- och ställningsbaslinjer (L2, L5)   → RQ1, RQ2
  → LDA över tid, TF-IDF-nyckelord, t-SNE/KMeans, felanalys (L4, L1, L3)  → RQ3
```

### 4.1 Dataset och förbehandling
- **Skrapning** (kickoff: "Collecting your own data"): `src/crawl_asap.py`, cachad och långsam.
- **Tolkning:** intervjuns huvud (event, datum, talare, matchnummer, resultat) och talarturer (`NAMN:` jämfört med `Q.`). Behåll bara svaren och ta bort moderator och boilerplate.
- **NER-maskning (L3):** spaCy `en_core_web_md` hittar PERSON, ORG och GPE och ersätter dem med platshållare (`[PERSON]`, `[TEAM]`, `[CITY]`), så att modellerna inte lär sig "Blackhawks = vinnare". Utvärdera maskningen på ett litet handannoterat urval (precision och recall, L3 problem 1), med en enkel efterbehandlare för lagnamn som NER missar (L3 problem 3).
- **Entity linking (L3 problem 4–6):** koppla talare till lag. Kunskapsbasen är laguppställningar (NHL-API eller Hockey-Reference), och kontexten är eventets titel och vilka andra talare som finns i samma intervju. Baslinje: tränarna listas manuellt.
- **Två analysenheter:**
  - **Intervju** (~3 400 dokument): en person efter en match, med etiketten *vann/förlorade matchen*.
  - **Lag × match** (~600 dokument): alla svar från ett lag mellan match k och k+1, med etiketterna *vinner nästa match* och *vinner serien* samt ställningen efter match k.

### 4.2 Representationer (L1, L4)
- **Count-vektorer** (`CountVectorizer`) för Naive Bayes och LDA.
- **TF-IDF** (`TfidfVectorizer`, lemman, ord och ordpar) för logistisk regression och nyckelord.
- **Dense embeddings** (`SentenceTransformer`, t.ex. `google/embeddinggemma-2` som i labbarna) per svar, med medelvärde per dokument.
- *Tillägg utanför labbarna:* VADER-sentiment och andelen "vi" jämfört med "jag" som några få tolkningsbara features.

### 4.3 RQ1: klassificera matchresultatet från texten (L2, L1, L5)
Enhet: intervju. Etikett: vann eller förlorade laget matchen.

| Modell | Lab |
|---|---|
| `DummyClassifier` (majoritetsklass, stratifierad) | L2, baslinjer |
| `CountVectorizer` + `MultinomialNB` | L2 |
| TF-IDF + logistisk regression | L1 + L2 |
| Embeddings + logistisk regression | L1, L4 |
| Finjusterad BERT (engelsk, t.ex. `bert-base-uncased`) med `Trainer` | L2 problem 6 |
| Zero-shot-LLM (Gemma-4-it: "Låter talaren som att laget vann?") | L5 |

- Utvärdera med `classification_report`, macro-F1 och confusion matrix (L2). Hantera obalans, t.ex. med fler spelare än tränare (L2 problem 4).
- Jämför spelare och tränare separat.
- Den här uppgiften fungerar också som en **positiv kontroll**: om representationerna fungerar ska det gå bra att förutsäga resultatet av en match som redan är spelad.

### 4.4 RQ2: förutsäga framtiden (kärnfrågan)
Enhet: lag × match. Etikett: *vinner nästa match* (fler datapunkter) och *vinner serien*.

1. **Bara ställningen:** logistisk regression på ställningen (+ hemmafördel). *Baslinjen att slå.*
2. **Bara text:** NB, TF-IDF+LR, embeddings+LR (+ eventuellt BERT eller LLM).
3. **Ställningen + text.**

- **Parvis upplägg:** skillnaden mellan lag A och lag B per serie och match, så att samma utfall inte räknas två gånger.
- **Mått:** AUC, F1 och log-loss per k, med varians över folds och seeds.
- *Tillägg utanför labbarna:* bootstrap eller permutationstest (blanda om texterna inom samma ställning) för att avgöra om modell 3 är signifikant bättre än modell 1. Ett nollresultat är ett giltigt svar.

### 4.5 RQ3: vad pratar vinnare och förlorare om? (L4, L1, L3)
- **LDA** (gensim, välj antal topics med perplexity, L4 problem 5–6): topicfördelning efter vinst och förlust, och **utvecklingen genom serien** (match 1 → 7). Det är projektets tidsdimension.
- **Nyckelord med TF-IDF** (L1 problem 2) för vinst- och förlustdokument, och för spelare och tränare.
- **Embeddings + t-SNE** (L4) färgade efter resultat och roll. **KMeans + klusterbeskrivning** (L4 problem 3–4) för att hitta typer av intervjuer.
- **Feature importance:** de tyngsta orden i NB och LR.
- **Felanalys** (L3, kickoff): läs intervjuer och serier där modellerna hade fel.

### 4.6 Utvärderingsfällor (från Lones, "How to avoid ML pitfalls")
- **Uppdelning:** gruppera efter **serie** (samma serie får aldrig förekomma i både tränings- och testdata). Gör en extra körning där modellerna tränas på äldre år och testas på nyare.
- **Läckage:**
  - RQ2 använder bara intervjuer före match k+1.
  - Intervjuer efter seriens sista match används aldrig för att förutsäga serien.
  - Egennamn maskeras.
  - Ord som direkt avslöjar ställningen ("Game 7", "eliminated") diskuteras och testas i en ablation.
- Rapportera allt relativt baslinjerna. "X fungerar bra" betyder inget utan jämförelse.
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

Uppdaterad 2026-12-09. **Kodfrys 23 december**, texten skrivs mellan jul och nyår, inlämning vecka 3. Koden skrivs med Claude: räkna med **1 kodningsdag** (ons 9 dec) för hela analysen plus **1 dag** (ons 16 dec) för grafer och justeringar. Upptagen tor 10, fre 11, mån 14 och tor 17 dec. Resten av tiden är körningar, granskning och buffert. GPU-körningar (BERT och LLM) görs på LiU:s maskiner via ssh hemifrån, utan kö.

| Datum | Vecka | Steg | Klart när |
|---|---|---|---|
| **ons 9 dec** (idag) | 50 | **Kodningsdag.** `mask_entities.py` → `represent.py` (Count/TF-IDF/embeddings) → `classify.py` (RQ1: Dummy, NB, TF-IDF+LR, emb+LR; BERT och LLM testas på 50 intervjuer) → `predict_future.py` (RQ2: ställning/text/båda, grupperad CV) → `topics.py` (RQ3: LDA, nyckelord). Allt körs end-to-end lokalt på ett urval. Mejla läraren med pitchen. | Ett kommando ger alla tabeller på urvalet; mejlet skickat |
| tor 10–fre 11 dec | 50 | Upptagen. | |
| (lör 12–sön 13 dec) | 50 | Valfritt: starta GPU-körningen via ssh om du har en stund. | |
| mån 14 dec | 51 | Upptagen. | |
| **tis 15 dec** | 51 | **Körningsdag.** Hela pipelinen på LiU:s GPU via ssh: klassiska modeller, BERT, Gemma, flera seeds. Granska resultaten: läckage, rimliga baslinjer, konstiga fel. | Alla siffror till tabell RQ1 och RQ2 |
| **ons 16 dec** | 51 | **Grafdag.** `figures.py`: ämnen över serien (vinst/förlust), RQ2 per k, t-SNE, förväxlingsmatris. Felanalys (exempel på felklassade intervjuer). | Alla figurer som pdf i `report/figures/` |
| tor 17 dec | 51 | Upptagen. | |
| fre 18 dec | 51 | Buffert: justera efter lärarens svar, robusthetskörningar (tidsuppdelad split, med/utan maskning), fyll i tabellerna i `main.tex`. | Tabellerna i rapporten är ifyllda |
| mån 21–ons 23 dec | 52 | Buffert och städning: README, en kommandokedja som återskapar allt, frys koden (git-tagg). | **Kodfrys 23 dec** |
| 24–26 dec | 52 | Jul, ledigt. | |
| 27 dec–1 jan | 52–53 | **Skriv texten:** Data → Method → Results → Analysis → Introduction/Background → Conclusion, Limitations. | Fullständigt utkast |
| 4–15 jan | 1–2 | Korta till ≤ 6 sidor, abstract (≤ 200 ord), Related Work, kontrollera referenser, AI-deklaration, kodlänk, korrekturläs. | Färdig pdf |
| vecka 3 | 3 | **Lämna in** (kolla exakt datum i Lisam). | Inlämnat |

Risker i tidsplanen: att läraren vill ändra en RQ (buffert 17–23 dec), att LLM-körningen tar längre tid än väntat (kör en mindre Gemma eller korta intervjuerna till de första N tokens).

## 7. Föreslagen repostruktur
```
postgame-signals/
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
│   ├── link_speakers.py    # entity linking talare → lag (L3)
│   ├── mask_entities.py    # NER-maskning av egennamn (L3)
│   ├── represent.py        # Count, TF-IDF, embeddings (L1, L4)
│   ├── classify.py         # NB, LR, BERT, LLM + baslinjer (L2, L5): RQ1, RQ2
│   └── topics.py           # LDA, nyckelord, t-SNE/KMeans (L4, L1): RQ3
├── notebooks/              # utforskning och figurer
└── report/                 # ACL-mallen (LaTeX)
```

## 8. Risker och åtgärder

| Risk | Åtgärd |
|---|---|
| ASAP täcker färre år eller rundor än väntat | Inventera först. Utöka till NCAA Frozen Four eller andra sporter på ASAP om det behövs. |
| För få serier för RQ2 (litet n) | Förutsäg *nästa match* (lag × match, fler datapunkter) och inte bara serien. Rapportera tydlig osäkerhet. RQ1 och RQ3 bär rapporten om RQ2 blir svag. |
| Svårt att koppla talare till lag | Börja med tränare och kaptener; använd laguppställningar och eventens titlar; lämna osäkra fall utanför och rapportera hur många. |
| Språket speglar bara resultatet | Det är själva frågan: jämförelsen med en kontextbaslinje svarar på den. |
| Ojämn täckning över tid | Kontrollera för år och diskutera det som en begränsning. |

## 9. Lärdomar från den tidigare piloten (YouTube, avskedsidén)
Den första idén ("kan man ana att en tränare får sparken utifrån presskonferenserna?") testades med ett pilotskript (`project/pilot/pilot_fetch.py` i lab-repot):
- Boston Bruins lade upp ~40 tränarvideor på 8 veckor; St. Louis Blues blandar tränare och spelare i samma "Postgame Interviews"-video; Chicago gick inte att hitta.
- YouTube **spärrade IP-adressen** (`IpBlocked`) efter ~28 transkripthämtningar med `youtube-transcript-api`.
- Idén lades ner till förmån för ASAP Sports (ren text, talarna redan uppdelade, inga transkriberingsproblem). Idén kan vara en möjlig framtida utbyggnad.

## 10. Status och nästa steg
Klart (2026-12-07):
- uv-projekt (`pyproject.toml`) och `src/crawl_asap.py` (events → inventering → nedladdning, cachad och throttlad).
- Inventering och nedladdning: alla 3 403 intervjuer i 56 event är cachade (65 MB).
- `src/parse_transcripts.py` → `data/interim/interviews.parquet` och `turns.parquet`: 70 717 turer (33 726 frågor, 36 991 svar), 2,84 miljoner ord i svaren, 93,7 % av svaren kopplade till en talare i sidhuvudet (med `show_player`-id).
  - Typ av dag: 1 660 matchdag, 1 682 träningsdag, 42 före match, 19 övriga.
  - Matchnummer finns i sidhuvudet t.o.m. 2016. 2017–2019 står det bara "Postgame/Pregame/Practice Day", så matchen måste kopplas via datum.
  - Resultat finns i sidhuvudet bara för ~480 intervjuer → **externa matchresultat behövs** (datum → match, resultat, ställning).
  - Att rensa i kopplingssteget: moderatorer (`THE MODERATOR`, `JAMEY HORAN` m.fl.), tv- och ligafolk (`COMMISSIONER BETTMAN`, `PIERRE McGUIRE`), stavfel i talarnamn, 2016 års dubblerade östra konferensfinal och 1998 års extra event `NHL STANLEY CUP`.

- `src/fetch_results.py` (2026-12-08) hämtar resultat från NHL:s öppna API (`api-web.nhle.com`, cachat i `data/raw/nhl/`):
  - `games.parquet`: 54 serier och 315 matcher med datum, lag, mål och övertid.
  - `team_games.parquet`: 630 rader (lag × match) med utfall, ställning efter match k, vinst i nästa match och seriesegrare.
  - `interview_games.parquet`: varje intervju kopplad till serie och match via event och datum. Fördelning: 1 664 efter match, 1 423 mellan matcher (efter match k, före k+1), 269 dagen före match 1 (mediadag) och 43 före match.
  - Kontroll: alla 482 resultat i sidhuvudena stämmer med API:t (100 %). Bara 1 matchnummer i sidhuvudet avviker från API:ts match det datumet (2004 WCF, intervju 34471).
  - Event 24838 (1998, `NHL STANLEY CUP`, 4 sidor) är uteslutet: datumen matchar ingen match. 2016 års dubblerade östra konferensfinal hamnar i samma serie.
  - Första baslinjesiffror (de 54 serierna, okorrigerat):
    - laget som leder serien vinner den i 78,5 % av fallen
    - ett lag som vann senaste matchen vinner nästa i bara 44,8 % av fallen
    - ställningen säger alltså mycket om seriesegraren men nästan inget om nästa match, vilket är intressant för RQ2
  - Obs: sidor märkta "Game N" på matchdagen kan fortfarande vara intervjuer från morgonträningen. Det går inte att avgöra från sidhuvudet, så det kan behöva kontrolleras i texten.

- `src/link_speakers.py` (2026-12-08) gör entity linking av talare (L3) mot en kunskapsbas från NHL-API:t: säsongstrupper för de två lagen i varje serie plus huvudtränare per match (`/gamecenter/{id}/right-rail`).
  - Steg: omnämnande → talare (sidhuvudets h3, fuzzy för stavfel) → roll (stopplista för moderatorer, liga, media och läkare; "COACH"-etikett per serie) → lag (trupp: exakt namn, efternamn + initial, fuzzy; tränarlistan; annars spridning via delade intervjuer).
  - Resultat: 1 418 talare (serie × person). Lagkopplade spelare: 1 163 exakt, 23 efternamn, 6 fuzzy. 111 huvudtränare via tränarlistan. 60 personal (GM, ägare) via spridning. 55 okända.
  - 99,7 % av spelarnas och tränarnas svarsord har ett lag. Ordandelar: tränare 52 %, spelare 44 %, personal 1,5 %, okända 1,5 %, uteslutna 1,3 %.
  - De okända är mest intervjuer som inte hör till serien (draftkandidater 2007, prisnominerade 2013, legender), plus Rick Ley (tillförordnad TOR-tränare 2002) och Rick Bowness (assisterande TBL 2015).
  - Utdata: `speakers.parquet`, `answers.parquet` (svarsturer med roll, lag och motståndare) och `interview_teams.parquet` (dominerande lag per intervju; 3 346 av 3 403 intervjuer, bara 36 blandade).
  - Datamängd för RQ1: 1 635 intervjuer efter match med lag och utfall (55,8 % vinster; 858 tränare, 721 spelare, 56 blandade; 1,07 miljoner ord).

Nästa steg:
1. `mask_entities.py` (L3): NER-maskning med spaCy (lag, städer, personnamn) plus maskning av ord som avslöjar resultatet (för RQ1).
2. Baslinje för RQ2: vinstandel givet ställningen. Överväg alla fyra rundor 1997–2019 för en stabilare skattning.
3. Representationer och klassificering för RQ1 och RQ2, sedan LDA och övrig tolkning för RQ3.
4. Mejla eller boka ett möte med läraren och pitcha RQ1–RQ3 (den här veckan).
