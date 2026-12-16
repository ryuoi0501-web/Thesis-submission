# Next-day WTI Forecasting and Simulated Trading

This project compares 12 strategies using Ridge, GRU, and BiGRU with four input configurations per model: price only, price plus headline counts and missing-data indicators, that same information plus FinBERT sentiment, and that same information plus CrudeBERT sentiment.


## Sanitized release

This repository starts with an independent Git history. Each headline is represented by SHA-256 of its exact UTF-8 text, with no normalization or salt. The 9,803 records retain their order, UTC batch dates, and numerical sentiment scores. Raw headlines, article URLs, publishers, Word files, and manuscript drafts are excluded. Known headline text can be checked against these hashes, so they provide pseudonymous identifiers with no guarantee of anonymity.

The standard reproduction runs from the preserved daily sentiment aggregates. Optional rescoring requires access to the original private CSV. Rescoring writes plaintext headlines only to the Git-ignored `data/local_only/` output directory. Keep that directory private.

## Reproduce the results

Use Linux or Windows with WSL2, Python 3.12, and a CPU. The repository includes price data, headline hashes with sentiment scores, daily sentiment aggregates, and trained forecasting models. After installing dependencies, you can run the reproduction offline.

```bash
git clone --single-branch --branch main https://github.com/ryuoi0501-web/Thesis-submission.git
cd Thesis-submission/crude_sentiment
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-wti-forecast.txt
python src/wti_reproduce.py
```

The script recomputes forecasts for 62 validation sessions and 128 test sessions using the saved weights, then checks dates, predictions, and trading signals against the archived results. It uses the verified signals and bundled opening and closing prices to recompute profit, win rates, maximum losses, drawdowns, and block-bootstrap tests. On success, it prints `Verified 12 strategies, 128 test sessions and 66 pairs` and the output directory. Each run writes to a new `data/local_only/replay-*/` directory. This procedure reproduces inference and evaluation using fixed trained models. The retained inputs and extracted inference and evaluation code have SHA-256 hashes in `data/reproduction.json`. The frozen configuration records the retained model weights. Provenance checksums have been regenerated for this sanitized release while preserving all forecast and evaluation values.

| Information | Files |
|---|---|
| Training periods, weights, shared threshold, and forecast errors | [Frozen configuration](crude_sentiment/data/wti_next_day_sentiment_trades_v1/frozen.json), [validation](crude_sentiment/data/wti_next_day_sentiment_trades_v1/validation.json), [test](crude_sentiment/data/wti_next_day_sentiment_trades_v1/test.json) |
| Net profit, 15 input comparisons, and cost sensitivity | [Evaluation metrics](crude_sentiment/data/wti_next_day_open_close_v1/metrics.json), [trading and risk explanation in Japanese](crude_sentiment/docs/WTI_NEXT_DAY_OPEN_CLOSE.md) |
| Twelve comparisons against no trading and 66 strategy pairs | [One-sided tests against no trading](crude_sentiment/data/wti_next_day_open_close_v1/wti_profit_vs_flat_12.csv), [two-sided pairwise tests](crude_sentiment/data/wti_next_day_open_close_v1/wti_profit_pairwise_66.csv) |
| Win rates, downside risk, and position changes across inputs | [Risk metrics](crude_sentiment/data/wti_next_day_open_close_v1/risk_metrics.csv), [position changes](crude_sentiment/data/wti_next_day_open_close_v1/wti_sentiment_position_changes.csv) |

The forecast target is the change from the decision day's EIA front-month settlement price to the next trading day's settlement price. Simulated trades enter at the next session's opening price and exit at its closing price, with a position equivalent to one contract (1,000 barrels) and assumed costs of 3.3 basis points on each side. Across the 128 retrospective test sessions from October 3, 2023, through April 5, 2024, BiGRU with CrudeBERT achieved the lowest forecast MAE (USD 1.2443 per barrel). Price-only Ridge produced the highest net profit (USD 29,610.63 over 112 trades). Its comparison against no trading yielded a Holm-adjusted p-value of 0.3898 across 12 comparisons. These simulations use previously examined dates and a continuous front-month representative price series.

## Model training periods

### WTI price forecasting models

Ridge, GRU, and BiGRU each have four fitted variants. All 12 variants used the same 141 training decision dates, drawn from two separate intervals, with five consecutive trading sessions of features per training example. Each fit used EIA front-month settlement prices. The news variants added headline counts and coverage indicators, with the FinBERT and CrudeBERT variants also adding their respective sentiment scores. Those scores came from GDELT batches dated before each decision. [Frozen model configuration](crude_sentiment/data/wti_next_day_sentiment_trades_v1/frozen.json)

| Eligible training interval (inclusive) | Retained decision dates (first to last) | Training examples | Latest 1-session target | Latest 3-session target |
|---|---|---:|---|---|
| 2022-07-01 to 2023-03-07 | 2022-08-15 to 2023-03-02 | 126 | 2023-03-03 | 2023-03-07 |
| 2023-05-02 to 2023-06-30 | 2023-06-06 to 2023-06-27 | 15 | 2023-06-28 | 2023-06-30 |

The counts reflect the original training filters. Each example had to keep the earliest settlement used by its feature window and its three-session target inside a single eligible interval. The fit also excluded examples when the 20-session root-mean-square relative price move exceeded 3% on any input session. March 8 through May 1, 2023 fell outside the fitting intervals. The last retained decision was June 27, with its one-session target on June 28 and its three-session target on June 30.

| Forecasting model | Previously fitted weights used in the final comparison | Weights fitted for the final comparison |
|---|---|---|
| Ridge | None | Price only, price plus news metadata, plus FinBERT score, and plus CrudeBERT score |
| GRU | Price only, price plus news metadata, and plus CrudeBERT score | Price plus news metadata and FinBERT score |
| BiGRU | Price only, price plus news metadata, and plus CrudeBERT score | Price plus news metadata and FinBERT score |

All forecast fits used one-session and three-session settlement-price changes as training targets. The earlier development comparison selected BiGRU for the one-session horizon and GRU for the three-session horizon using folds from December 2022, January–March 2023, and April–June 2023. The final comparison takes the **one-session output** of every model, including the previously selected GRU. [Model weights and inputs](crude_sentiment/data/wti_next_day_sentiment_trades_v1/frozen.json), [forecast and trading report](crude_sentiment/docs/WTI_NEXT_DAY_SENTIMENT_TRADES.md)

| Evaluation stage | Forecast decision dates | Next-session price dates | Sessions |
|---|---|---|---:|
| Validation | 2023-07-03 to 2023-09-28 | 2023-07-05 to 2023-09-29 | 62 |
| Retrospective test | 2023-10-02 to 2024-04-04 | 2023-10-03 to 2024-04-05 | 128 |

Both evaluation periods use the frozen weights. The simulated test trades use the next-session opening and closing prices. [Validation results](crude_sentiment/data/wti_next_day_sentiment_trades_v1/validation.json), [test results](crude_sentiment/data/wti_next_day_sentiment_trades_v1/test.json), [execution report](crude_sentiment/docs/WTI_NEXT_DAY_OPEN_CLOSE.md)

### Sentiment model training provenance

The project used FinBERT and CrudeBERT as fixed text classifiers to score GDELT headlines. Neither classifier was fine-tuned on the forecasting sample. The corpus dates below describe the providers' documented training data.

| Classifier | Documented upstream training and dates | Checkpoint evidence |
|---|---|---|
| FinBERT | Aracı's study reports a Reuters TRC2-financial corpus drawn from articles published in **2008–2010** for financial-domain pretraining and Financial PhraseBank for sentiment fine-tuning. The paper does not list calendar dates for the individual PhraseBank training examples. | The weights used in this project match the tensors in the archived **2020-12-24** revision. That is a checkpoint date. [Paper, §4.2](https://arxiv.org/abs/1908.10063), [archived checkpoint](https://huggingface.co/ProsusAI/finbert/tree/5fcfed04a2ca89adf4170ec0a4715103ed7745db), [weight audit](crude_sentiment/data/wti_research_20210402_20260921/finbert_historical_audit.json) |
| CrudeBERT | Kaplan et al. report an oil-news corpus of about 46,000 headlines published from **2000-01-01 to 2021-04-01**. They used a labeled subset of that corpus for the classifier study. The paper provides the collection bounds without listing the dates of the individual fine-tuning examples. | The used weight file matches the archived **2021-12-13** revision by SHA-256. That is a checkpoint date. [Paper, §§3.1.1 and 3.4](https://www.scitepress.org/Papers/2023/117496/117496.pdf), [archived checkpoint](https://huggingface.co/Captain-1337/CrudeBERT/tree/269c37e68ea7f0aaea31c8cfcac24c774f55f524), [weight audit](crude_sentiment/data/wti_crudebert_dated_v1/provenance.json) |

## Optional headline rescoring

Supply the original private headline CSV separately and run the following commands in the same virtual environment. The original CSV must match the archived input checksum and every ordered headline hash. The default reproduction uses the stored daily aggregates. On the first run, the script downloads fixed revisions of CrudeBERT, FinBERT, and their associated configuration and vocabulary files from Hugging Face. Scoring 9,803 headlines on a CPU takes longer than the standard reproduction.

```bash
python -m pip install 'transformers==4.48.3'
python src/wti_rescore.py --headlines /path/to/private/headlines.csv
```

The script verifies SHA-256 hashes for the headlines, coverage data, model weights, configurations, and vocabularies. It calculates each headline's score as the positive probability minus the negative probability and averages scores by UTC GDELT batch date. Days without headlines have empty averages. Outputs are `headline_scores.csv`, `daily_sentiment.csv`, and `job.json` in `data/local_only/rescored/`. For another run, specify a new output directory, for example `python src/wti_rescore.py --headlines /path/to/private/headlines.csv --output data/local_only/rescored-2`. [Archived scores and model revisions](crude_sentiment/data/gdelt_sentiment_20190923_20260921_merged)

Rescoring all 9,803 headlines across 2,556 dates reproduced dates, counts, and other nonnumeric fields. The maximum absolute differences on the tested CPU environment were 0.0000166 for headline scores and 0.0000135 for daily means. Floating-point differences can occur during rescoring. Use the bundled scores when checking the archived evaluation results.

## Run the code tests

```bash
python -m unittest discover -s tests
```

The suite checks session alignment, execution costs, finite-sample tail risk, hash-only news alignment, daily aggregate reconstruction, and rejection of changed private headline inputs. The reproduction command above also checks both forecast periods, all 12 strategies, profit, risk metrics, and 66 pairwise comparisons against the archived outputs.

## Repository contents

- `crude_sentiment/src/` contains the final inference, trading, statistical evaluation, and optional headline scoring code.
- `crude_sentiment/tests/` contains the execution and tail-risk tests.
- `crude_sentiment/data/` contains prices, hashed headline records and scores, daily aggregates, fixed model weights, provenance audits, and final validation and test results.
- `crude_sentiment/docs/` contains final evaluation reports and a comparison figure.
- `crude_sentiment/data/local_only/` holds generated results and downloaded NLP weights and is excluded from Git.

## Data sources

- **Forecast settlement prices** come from the US EIA's Crude Oil Futures Contract 1 series. **Daily prices for simulated execution** come from Guillem SD (Kaggle username `guillemservera`), *Oil, Gas & Other Fuels Futures Data*, version 191. The repository includes the unmodified `individual_data/Crude_Oil_data.csv` under the source's CC BY-NC 4.0 license. Its SHA-256 is `8baff5b7d3ae24f20a2d91476146de84c75c7c4d042cc3c6d99b645c5bd4fb2f`. [EIA](https://www.eia.gov/dnav/pet/pet_pri_fut_s1_d.htm), [Kaggle version 191](https://www.kaggle.com/datasets/guillemservera/fuels-futures-data/versions/191), [license](https://creativecommons.org/licenses/by-nc/4.0/), [bundled CSV](crude_sentiment/data/kaggle_wti_v191/Crude_Oil_data.csv)
- **Headlines** come from GDELT GKG, filtered by source and keywords. Batch dates record GDELT collection dates. Exact article publication times and availability at order entry remain uncertain. [GDELT](https://www.gdeltproject.org/), [hashed headline records and coverage](crude_sentiment/data/gdelt_headlines_20190923_20260921_merged/exports)

## Third-party notices

Kaggle data is subject to CC BY-NC 4.0. The fixed FinBERT revision declares CC BY-NC-SA 4.0. The fixed CrudeBERT revision has no explicit license declaration in its model metadata. Obtain any necessary permissions before using or redistributing third-party material. NLP model weights are downloaded locally for optional rescoring. Attribution for the public data and model providers is retained.

[FinBERT fixed revision](https://huggingface.co/ProsusAI/finbert/tree/0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031), [CrudeBERT fixed revision](https://huggingface.co/Captain-1337/CrudeBERT/tree/a1cd8d1e58c01fcc350f04755e18e04e53d367ac)
