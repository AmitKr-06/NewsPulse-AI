# NB4 error analysis (TEST, EXP-06 FinBERT (fine-tuned))

Total errors: 2332; high-confidence (>=0.9): 425.

## Confusions

| true | pred | errors |
|---|---|---|
| neutral | positive | 828 |
| neutral | negative | 470 |
| positive | neutral | 470 |
| negative | neutral | 293 |
| positive | negative | 160 |
| negative | positive | 111 |

## Highest error-rate sources (n>=60)

| netloc | n | error_rate |
|---|---|---|
| www.finnewsnetwork.com.au | 64 | 0.3281 |
| knoxdaily.com | 62 | 0.2419 |
| techcrunch.com | 171 | 0.2281 |
| www.androidheadlines.com | 69 | 0.2174 |
| www.investors.com | 325 | 0.2154 |
| www.eetimes.com | 79 | 0.2152 |
| www.spglobal.com | 108 | 0.2130 |
| www.smh.com.au | 820 | 0.2110 |
