"""Start a local bank marketing demo with python -m app.demo."""

import argparse
from functools import partial
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import pandas as pd

from src.data import FEATURE_COLUMNS, NUMERIC_FEATURES
from src.predict import load_predictor, predict_rows


FIELD_LABELS = {
    "default": "Credit in default",
    "housing": "Housing loan",
    "loan": "Personal loan",
    "contact": "Contact type",
    "day": "Day of month",
    "campaign": "Contacts this campaign",
    "pdays": "Days since previous contact (-1 if none)",
    "previous": "Contacts in earlier campaigns",
    "poutcome": "Previous campaign outcome",
}
FIELD_OPTIONS = {
    "job": (
        "admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
        "self-employed", "services", "student", "technician", "unemployed", "unknown",
    ),
    "marital": ("divorced", "married", "single"),
    "education": ("primary", "secondary", "tertiary", "unknown"),
    "default": ("no", "yes"),
    "housing": ("no", "yes"),
    "loan": ("no", "yes"),
    "contact": ("cellular", "telephone", "unknown"),
    "month": ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"),
    "poutcome": ("failure", "other", "success", "unknown"),
}


def render_field(field, value):
    label = FIELD_LABELS.get(field, field.capitalize())
    if field in NUMERIC_FEATURES:
        control = f'<input type="number" name="{field}" value="{escape(str(value))}" required>'
    else:
        options = "".join(
            f'<option{" selected" if option == value else ""}>{option}</option>'
            for option in FIELD_OPTIONS[field]
        )
        control = f'<select name="{field}">{options}</select>'
    return f"<label>{label}{control}</label>"


def render_page(template, values, result=""):
    fields = "\n".join(render_field(field, values[field]) for field in FEATURE_COLUMNS)
    message = f'<p class="result" role="status">{escape(result)}</p>' if result else ""
    return template.replace("{{fields}}", fields).replace("{{result}}", message).encode("utf-8")


class DemoHandler(BaseHTTPRequestHandler):
    def __init__(self, request, address, server, *, predictor, defaults, template):
        self.predictor = predictor
        self.defaults = defaults
        self.template = template
        super().__init__(request, address, server)

    def show_page(self, values, result=""):
        body = render_page(self.template, values, result)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/":
            self.send_error(404)
            return
        self.show_page(self.defaults)

    def do_POST(self):
        if self.path != "/":
            self.send_error(404)
            return
        body = self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8")
        values = {key: items[0] for key, items in parse_qs(body, keep_blank_values=True).items()}
        try:
            row = predict_rows(pd.DataFrame([values]), *self.predictor).iloc[0]
            cutoff = self.predictor[2]["threshold"]
            result = (
                f"Prediction {row['prediction'].upper()}. "
                f"Subscription score {row['subscription_score']:.1%}, cutoff {cutoff:.1%}."
            )
        except ValueError as error:
            result = str(error)
        self.show_page({**self.defaults, **values}, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    app_dir = Path(__file__).resolve().parent
    predictor = load_predictor(args.model_dir)
    defaults = pd.read_csv(app_dir / "example.csv").iloc[0].to_dict()
    template = (app_dir / "index.html").read_text(encoding="utf-8")
    handler = partial(DemoHandler, predictor=predictor, defaults=defaults, template=template)
    with HTTPServer(("127.0.0.1", args.port), handler) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/. Press Ctrl+C to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
