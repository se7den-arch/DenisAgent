# csv-data-analyst

Agent conversațional de analiză a datelor, construit cu **Mistral Agents SDK**
(`mistralai-agents==1.1.0`). Îi dai un link către un fișier CSV din Google Drive
și pui întrebări în limbaj natural. Agentul preia fișierul prin conexiunea ta
Google Drive și răspunde cu numere reale, calculate din datele tale.

**Fără execuție arbitrară de cod.** Modelul are doar un set fix de unelte:

| Unealtă | Ce face |
| --- | --- |
| `load_csv` | Încarcă textul brut al unui CSV ca set de date activ al conversației |
| `load_csv_from_base64` | La fel, dar decodează conținutul returnat base64 de conectorul Drive |
| `describe_columns` | Descrie fiecare coloană: tip dedus, valori lipsă, valori distincte, min/max/medie |
| `filter_rows` | Returnează rândurile care îndeplinesc o condiție (`eq`, `gt`, `contains`, `in`, …) |
| `groupby_aggregate` | Grupează și calculează agregări (`count`, `sum`, `mean`, `min`, `max`, …) |

Recuperarea fișierului din Drive se face prin conectorul **Google Drive**
(`google_drive_mcp`), care acționează cu identitatea utilizatorului care rulează
sesiunea — fiecare utilizator își vede propriile fișiere.

## Memoria conversației

Fișierul încărcat rămâne activ pentru toată sesiunea: follow-up-urile nu cer din
nou linkul. Conținutul brut este păstrat și pe disc (`DATA_DIR`, implicit
`/tmp/csv-data-analyst`), ca agentul să-l regăsească și după repornirea
workerului. O sesiune poate rămâne inactivă după 4 ore și se termină la 24 de
ore după prima rulare; limitele se pot schimba prin `ENV` în Dockerfile.

## Rulare locală

```bash
echo 'MISTRAL_API_KEY=...' > .env
uv sync
uv run agents chat
```

## Deploy gestionat pe Mistral Cloud

```bash
git add -A && git commit -m "csv-data-analyst" && git push
mistral agents deploy
```

Deploy-ul creează un **workflow managed deployment** înregistrat sub numele
`csv-data-analyst`, hardenit automat (agentul acționează în numele
utilizatorului sesiunii, prin conectorul Drive).

## Interactare prin Vibe

După deploy, deschide agentul în Vibe la adresa afișată de deploy:

```
https://chat.mistral.ai/managed-agents/csv-data-analyst
```

Sau, din terminal: `mistral agents chat csv-data-analyst`.
