import requests
import json

BASE_URL = "http://3.108.8.61:8990"
PRED_PATH = "predictions.json"

NAME = 'Akiladithya R'
EMAIL = 'akil.adi1025@gmail.com'
ROLL_NUMBER = '2303717610421004'
COLLEGE_NAME = 'Coimbatore Institute of Technology (CIT)'

def _print_error(resp) -> None:
    print(f"Request failed: {resp.status_code} {resp.reason}")
    try:
        detail = resp.json().get("detail", resp.text)
    except ValueError:
        print(resp.text)
        return

    if isinstance(detail, dict):
        header = detail.get("error", "Validation failed")
        print(header)
        problems = detail.get("problems", [])
        if isinstance(problems, list):
            for p in problems:
                print(f"  - {p}")
        else:
            print(f"  {problems}")
        for k, v in detail.items():
            if k not in ("error", "problems"):
                print(f"  {k}: {v}")
    else:
        print(detail)

def submit_predictions():
    url = f"{BASE_URL}/submit"
    print(f"Submitting predictions.json for {NAME} ({ROLL_NUMBER})...")
    
    with open(PRED_PATH, "rb") as f:
        files = {"predictions": (PRED_PATH, f, "application/json")}
        data = {
            "name": NAME,
            "email": EMAIL,
            "roll_number": ROLL_NUMBER,
            "college": COLLEGE_NAME
        }
        resp = requests.post(url, data=data, files=files, timeout=120)

    if not resp.ok:
        _print_error(resp)
        return {}

    return resp.json()

def print_results(result: dict) -> None:
    if not result:
        return

    per_field = result["per_field"]
    headers = ["field", "metric", "f1", "precision", "recall", "exact", "support"]
    rows = []
    for field, m in per_field.items():
        rows.append([
            field,
            m["metric"],
            f'{m["f1"]:.4f}',
            f'{m["precision"]:.4f}',
            f'{m["recall"]:.4f}',
            f'{m["exact"]:.4f}',
            str(m["support"]),
        ])

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]

    def fmt_row(cells):
        return "  ".join(c.ljust(w) for c, w in zip(cells, widths))

    print()
    print(fmt_row(headers))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print(fmt_row(r))
    print()

    print(f'This submission macro-F1 : {result["this_submission_macro_f1"]:.4f}')
    print(f'Best macro-F1 so far      : {result["best_macro_f1"]:.4f}  (at {result["best_at"]})')
    print(f'Attempts so far           : {result["attempts"]}')
    print(f'Attempts remaining        : {result["attempts_remaining"]}')

if __name__ == "__main__":
    res = submit_predictions()
    print_results(res)
