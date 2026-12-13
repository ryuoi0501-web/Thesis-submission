"""Re-score the merged corpus independently, without Git writes or working-tree inputs changing."""
import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

import gdelt_sentiment_durable as scorer

ROOT = scorer.PROJECT
ARCHIVE = ROOT / 'data/gdelt_sentiment_20190923_20260921_merged'
EXPORTS = ROOT / 'data/gdelt_headlines_20190923_20260921_merged/exports'
LOCAL = ROOT / 'data/local_only'
MODEL_FILES = (
    ('crude_model', 'crude_weights', 'crude/crude_bert_model.bin'),
    ('crude_model', 'crude_config', 'crude/config.json'),
    ('crude_tokenizer', 'crude_vocab', 'tokenizer/vocab.txt'),
    ('finbert_model', 'finbert_weights', 'finbert/model.safetensors'),
    ('finbert_model', 'finbert_config', 'finbert/config.json'),
    ('finbert_model', 'finbert_vocab', 'finbert/vocab.txt'),
)


def prepare_models(directory, job):
    for repository, key, relative in MODEL_FILES:
        path = directory / relative
        expected = job['model_sha256'][key]
        if path.exists():
            if scorer.fingerprint(path) != expected:
                raise ValueError(f'Model checksum mismatch: {path}')
            continue
        name, revision = job[repository].split('@')
        url = f'https://huggingface.co/{name}/resolve/{revision}/{path.name}'
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f'Downloading {relative}', flush=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            with urlopen(url, timeout=120) as source, staged.open('wb') as dest:
                shutil.copyfileobj(source, dest)
            if scorer.fingerprint(staged) != expected:
                raise ValueError(f'Download checksum mismatch: {relative}')
            staged.replace(path)


def verify_headline_hashes(rows, expected):
    """Check the privately supplied corpus against the release's ordered hashes."""
    if len(rows) != len(expected):
        raise ValueError('Private input and hashed release have different row counts')
    for index, (row, archived) in enumerate(zip(rows, expected, strict=True)):
        digest = hashlib.sha256(row['headline'].encode('utf-8')).hexdigest()
        if (str(index) != archived['index'] or digest != archived['headline_sha256']
                or row['batch_date_utc'] != archived['batch_date_utc']):
            raise ValueError(f'Private headline mismatch at index {index}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--headlines', type=Path, required=True,
                        help='Private original headline CSV, supplied outside this repository')
    parser.add_argument('--models', type=Path, default=LOCAL / 'rescore_models')
    parser.add_argument('--output', type=Path, default=LOCAL / 'rescored')
    args = parser.parse_args()
    scorer.INPUT = EXPORTS
    scorer.HEADLINES = args.headlines.resolve()
    scorer.MODELS = args.models.resolve()
    scorer.OUT = args.output.resolve()
    job = json.loads((ARCHIVE / 'job.json').read_text())
    scorer.validate_inputs(job)
    if not scorer.OUT.is_relative_to(LOCAL.resolve()):
        raise ValueError('Rescoring output must be inside the Git-ignored data/local_only directory')
    if scorer.OUT == ARCHIVE or scorer.OUT.exists() and any(scorer.OUT.iterdir()):
        raise ValueError('Choose a new or empty output directory')
    rows, coverage = scorer.input_rows()
    with (EXPORTS / 'headline_hashes.csv').open(encoding='utf-8', newline='') as stream:
        verify_headline_hashes(rows, list(csv.DictReader(stream)))
    prepare_models(scorer.MODELS, job)
    models = scorer.load_models()
    scorer.OUT.mkdir(exist_ok=True, parents=True)
    actual_job = scorer.expected_job()
    if actual_job['model_sha256'] != job['model_sha256']:
        raise ValueError('Model provenance mismatch')
    scored = []
    for start in range(0, len(rows), scorer.BATCH):
        titles = [r['headline'] for r in rows[start:start + scorer.BATCH]]
        scored.extend(scorer.infer(models, titles, start))
        if start % 512 == 0:
            print(f'{len(scored)}/{len(rows)}', flush=True)
    scorer.export(rows, coverage, scored)
    (scorer.OUT / 'job.json').write_text(json.dumps(actual_job, indent=2) + '\n')
    print(f'{len(scored)} headlines, {len(coverage)} days: {scorer.OUT}')


if __name__ == '__main__':
    main()
