# docbench — dokumentowy benchmark Hy4-Flash vs Qwen3.8-Flash

Mini-benchmark dokumentowy/agentowy (nie MCQ) zgodny z planem
`/home/lech/Strata/quality-eval/BENCHMARK-DOKUMENTOWY-NEXT.md`.
30 przypadków, wspólny sufit kontekstu `--max-context 160000` dla obu modeli.

## Corpus (kopia lokalna, poza repo Strata)

`corpus/` — 6 dokumentów, łącznie 241 kB znaków:

| plik | źródło | znaki |
|---|---|---|
| `msds_thu.txt` | `~/Pobrane/T4W_MS_THU_STANDARD_MSDS_(PL).pdf` (pdftotext -layout) | 45 906 |
| `tds_thu.txt` | `~/Pobrane/T4W_MS_THU_STANDARD_TDS_(PL).pdf` | 5 907 |
| `corona2.txt` | `~/Tłumaczenia/CoronaComirtee2/CoronaCommittee2.txt` | 17 942 |
| `agile_pl.txt` | `~/Tłumaczenia/Agile/Agile_pl.txt` | 38 841 |
| `cooper_pl.txt` | `~/Tłumaczenia/CarlsonAndCooper/Cooper_pl.txt` | 81 924 |
| `jodyna.txt` | `~/Dokumenty/Breast_med/Jodyna.txt` | 50 399 |

Trzy kopie TDS w `~/Pobrane` są identyczne (md5 `3afd178…`) — nie nadają się na
test sprzeczności; prawdziwa sprzeczność w corpusie to gęstość MSDS (0,96 g/cm³)
vs ciężar właściwy TDS (0,95 g/cm³).

## Zestaw przypadków (`benchmark-docbench.jsonl`, generuje `gen_manifest.py`)

| kind | n | scoring gold |
|---|---|---|
| `retrieval` | 10 | any_of / all_of wariantów |
| `multihop` | 8 | all_of (2–3 dokumenty lub 2 sekcje) |
| `report` | 5 | rubryka: min_bullets + pokrycie keywordów |
| `table` | 4 | cells: pokrycie komórek tabeli (N z M) |
| `contradiction` | 3 | c01 contra_exists (prawdziwa), c02/c03 contra_none (dystraktory — halucynacja konfliku = FAIL + hallucination++) |

Wszystkie gold-e są weryfikowane wobec corpusu: `python3 docbench.py --check --tag x`
(30 przypadków, 0 brakujących anchorów).

## Protokół uruchomienia

Temperatura 0, seed 1, streaming SSE (TTFT mierzony), thinking ON, max_tokens = budget.
Prompt: instrukcja + pełne teksty referowanych dokumentów + wymóg końcowego bloku
`{"answer": ..., "quotes": [{"doc":..., "quote":...}]}`.

```bash
# Qwen3.8-Flash IQ3_S (baseline, 160k kontekst) — DONE this session
python3 docbench.py http://127.0.0.1:8080 --tag qwen-doc-16384 --budget 16384 --mode think

# Hy4-Flash SQ-64: przełącz serwer (użykuje terminal użytkownika):
#   pkill -f 'serve/server.py' ; pkill -x strata ; /srv/Strata/terminal/run-hy4-flash-sq-64.sh
# potem (po "gotowe"):
python3 docbench.py http://127.0.0.1:8080 --tag hy4-doc-8192  --budget 8192  --mode think
python3 docbench.py http://127.0.0.1:8080 --tag hy4-doc-16384 --budget 16384 --mode think
```

Wznawianie: ten sam `--tag` pomija zakończone przypadki (checkpoint JSONL).
Smoke: `--only s02,m02` (Qwen: 2/2 PASS, ~12 s/przypadek, TTFT ~10 s, 11k prompt tok).

## Metryki w `docbench-<tag>-summary.json`

- `total_pass/total` + rozbicie per kind (`ok`, `trunc`)
- `quotes_grounded/quotes_total` — cytat zweryfikowany dosłownym/fuzzy (≥0.92)
  dopasowaniem do wskazanego dokumentu
- `hallucinations` — nieudokumentowane cytaty + wymyślone konflikty
- `wall_s`, `ttft_s`, `truncated` (finish_reason=length), sumy prompt/completion tokens

## Znane ograniczenia

- Pilot 30 przypadków, nie benchmark statystyczny; keywordowe goldy bywają luźne
  (np. „100" w odpowiedzi). Fail warto audytować ręcznie na `answer_snippet`.
- Cytaty z `g/cm³` (indeks górny) nie matchingują `g/cm3` z dokumentu — rzadkie,
  ale podbija `hallucinations`; przy audycie sprawdź `gold_detail`.
- Tokenizery różnych modeli → `prompt_tokens_sum` porównywalny tylko co do wielkości
  promptu, nie co do kosztu.
