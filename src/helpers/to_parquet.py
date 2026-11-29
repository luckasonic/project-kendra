'''convert data/ai_psychosis.csv to data/ai_psychosis.parquet in chunks with fixed dtypes.
writes column names, dtypes and row count to results/columns.txt.
the csv itself is never changed.'''
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'data' / 'ai_psychosis.csv'
OUT = ROOT / 'data' / 'ai_psychosis.parquet'
LOG = ROOT / 'results' / 'columns.txt'

STR, I64, F64, BOOL = pa.string(), pa.int64(), pa.float64(), pa.bool_()
TYPES = {
    'id': STR, 'type': STR, 'subreddit': STR, 'category': STR, 'author': STR,
    'created_utc': I64, 'created_dt': pa.timestamp('s'), 'month': STR,
    'score': I64, 'upvote_ratio': F64, 'title': STR, 'text': STR, 'n_words': I64,
    'mentions_ai': BOOL, 'thread_id': STR, 'parent_id': STR, 'is_submitter': BOOL,
    'num_comments': F64, 'num_crossposts': F64, 'total_awards_received': I64,
    'subreddit_subscribers': F64, 'over_18': BOOL, 'is_self': BOOL, 'is_video': BOOL,
    'is_gallery': BOOL, 'is_crosspost': BOOL, 'domain': STR, 'url': STR,
    'link_flair_text': STR, 'removed_by_category': STR, 'distinguished': STR,
    'stickied': BOOL, 'permalink': STR, 'thread_mentions_ai': BOOL,
}


def main():
    reader = pc.open_csv(
        SRC,
        read_options=pc.ReadOptions(block_size=64 << 20),
        parse_options=pc.ParseOptions(newlines_in_values=True),
        convert_options=pc.ConvertOptions(column_types=TYPES, strings_can_be_null=True),
    )
    schema = reader.schema
    missing = set(TYPES) ^ set(schema.names)
    if missing:
        raise SystemExit(f'column mismatch: {missing}')
    n = 0
    with pq.ParquetWriter(OUT, schema, compression='zstd') as w:
        for batch in reader:
            w.write_batch(batch)
            n += batch.num_rows
    LOG.parent.mkdir(exist_ok=True)
    with open(LOG, 'w', encoding='utf-8') as f:
        f.write(f'source: data/ai_psychosis.csv\nrows: {n}\ncolumns: {len(schema)}\n\n')
        for fld in schema:
            f.write(f'{fld.name}\t{fld.type}\n')
    print('rows', n, 'columns', len(schema), 'mb', round(OUT.stat().st_size / 2**20, 1))


if __name__ == '__main__':
    main()
