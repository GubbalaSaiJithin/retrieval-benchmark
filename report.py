"""Build a self-contained HTML report from query-level measurements."""
import json
from pathlib import Path

from evaluation import METRICS

LABELS = {"bm25": "BM25", "minilm": "MiniLM", "rrf": "Hybrid · RRF"}


def render(summary, rows):
    scores = summary["scores"]
    table = []
    for name, result in scores.items():
        cells = "".join(
            f'<td><span>{result[metric]:.4f}</span>'
            f'<i style="--pct:{result[metric] * 100:.2f}%" aria-hidden="true"></i></td>'
            for metric in METRICS
        )
        table.append(f'<tr><th scope="row">{LABELS[name]}</th>{cells}</tr>')
    data = summary["dataset"]
    template = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    fields = {
        "queries": f'{data["queries"]:,}',
        "documents": f'{data["documents"]:,}',
        "positive": f'{data["positive_pairs"]:,}',
        "table": "\n".join(table),
        "data": json.dumps({"pairs": summary["paired_ndcg@10"], "rows": rows},
                           separators=(",", ":"), allow_nan=False).replace("<", r"\u003c"),
    }
    for key, value in fields.items():
        template = template.replace("{{" + key + "}}", value)
    return template
