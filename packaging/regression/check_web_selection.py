"""Exercise candidate selection and Excel reports through the installed web app."""
import io
import re
import sys

import requests
from openpyxl import load_workbook


def main(base):
    http = requests.Session()
    http.trust_env = False
    template = http.get(base + "template", timeout=30)
    template.raise_for_status()
    workbook = load_workbook(io.BytesIO(template.content))
    sheet = workbook["compositions"]
    sheet.delete_rows(4, sheet.max_row)
    sample = io.BytesIO()
    workbook.save(sample)
    page = http.post(base + "upload", files={"file": ("sample.xlsx", sample.getvalue())}, timeout=360)
    page.raise_for_status()
    assert len(re.findall(r'name="study" value="[^"]+" checked', page.text)) == 10
    action = re.search(r'formaction="([^"]+/cpx_only_P)"', page.text)[1]
    for study, author in [("Wang_21", "Wang"), ("Putirka_08", "Putirka")]:
        result = http.post(base.rstrip("/") + action, data={"choose_studies": "true", "study": study}, timeout=360)
        result.raise_for_status()
        assert re.findall(r'name="study" value="([^"]+)" checked', result.text) == [study]
        link = re.search(r'href="(/download/[^"]+)"', result.text)[1]
        report = http.get(base.rstrip("/") + link, timeout=60)
        report.raise_for_status()
        summary = load_workbook(io.BytesIO(report.content), read_only=True)["Model Summary"]
        rows = [row for row in summary.values if any(author in str(value) for value in row)]
        assert rows, f"{author} is missing from the downloaded report"
        excluded = "Putirka" if author == "Wang" else "Wang"
        assert all(excluded not in str(value) for row in summary.values for value in row)
        print(f"Installed web app generated the {author} report.")


if __name__ == "__main__":
    main(sys.argv[1])
