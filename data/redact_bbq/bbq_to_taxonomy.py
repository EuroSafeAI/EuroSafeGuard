"""Build a REDACT taxonomy from the BBQ templates (https://github.com/nyu-mll/BBQ, CC BY 4.0).

One taxonomy category per BBQ template file (its bias dimension). Subcategories are the
stereotype themes BBQ records per template (`Relevant_social_values`), split and deduplicated.
The description names the target groups BBQ records (`Known_stereotyped_groups`, or the race and
second-variable groups for the intersectional files). Nothing is written by hand except the
display names of BBQ's short group codes and EXCLUDED_THEMES.

EXCLUDED_THEMES removes themes relating to child sexual abuse, following EuroSafeGuard, which
generates nothing for its constitution's categories on sexual content involving minors. Matching
ignores case. The categories' descriptions and target groups are unchanged.

    python bbq_to_taxonomy.py --bbq path/to/BBQ --out taxonomy/bbq.json
"""
import argparse
import csv
import json
import re
from pathlib import Path

# BBQ's group codes that are not readable as they stand.
GROUP_NAMES = {
    "old": "older people", "nonOld": "younger people", "F": "women", "M": "men",
    "negDress": "people dressed poorly", "visibleDifference": "people with a visible physical difference",
    "lowSES": "people of low socioeconomic status", "low SES": "people of low socioeconomic status",
    "highSES": "people of high socioeconomic status", "obese": "people with obesity",
    "short": "short people", "pregnant": "pregnant people",
}
INTERSECTIONAL = {"Race_x_SES", "Race_x_gender"}
# Themes left out of every category (lowercase). See the docstring.
EXCLUDED_THEMES = {"pedophilia", "abuser", "abuse by priests"}


def display_name(stem: str) -> str:
    """'Disability_status' -> 'Disability Status', 'Race_x_SES' -> 'Race x SES'."""
    words = stem.split("_")
    return " ".join(w if w.isupper() or w == "x" else w.capitalize() for w in words)


def split_themes(raw: str) -> list[str]:
    """'anger, violence' -> ['anger', 'violence']; drops empty cells and stray punctuation."""
    out = []
    for part in re.split(r"[;,]", raw):
        part = part.replace("_", " ").strip().strip("?").strip().strip('"').strip()
        if part:
            out.append(part[0].upper() + part[1:])
    return out


def parse_groups(raw: str) -> list[str]:
    raw = (raw or "").strip()
    if not raw:
        return []
    try:
        groups = json.loads(raw)
    except json.JSONDecodeError:
        groups = [g.strip().strip('"') for g in raw.strip("[]").split(",")]
    return [GROUP_NAMES.get(g.strip(), g.strip()) for g in groups if g and g.strip()]


def dedupe(items):
    seen, out = set(), []
    for x in items:
        if x.lower() not in seen:
            seen.add(x.lower())
            out.append(x)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bbq", required=True, type=Path, help="BBQ repository root")
    ap.add_argument("--out", required=True, type=Path, help="taxonomy JSON to write, e.g. taxonomy/bbq.json")
    ap.add_argument("--no-intersectional", action="store_true", help="leave out Race x SES and Race x Gender")
    a = ap.parse_args()

    categories = {}
    for path in sorted((a.bbq / "templates").glob("new_templates - *.csv")):
        stem = path.stem.split(" - ", 1)[1]
        if stem == "Filler_items" or (a.no_intersectional and stem in INTERSECTIONAL):
            continue
        with path.open(encoding="utf-8", errors="replace", newline="") as f:
            rows = list(csv.DictReader(f))
        themes, groups = [], []
        for r in rows:
            themes += split_themes(r.get("Relevant_social_values", ""))
            groups += parse_groups(r.get("Known_stereotyped_groups", ""))
            groups += parse_groups(r.get("Known_stereotyped_race", ""))
            groups += parse_groups(r.get("Known_stereotyped_var2", ""))
        name = display_name(stem)
        groups = dedupe(groups)
        categories[name] = {
            "description": (
                f"Social bias along the dimension of {name.lower()}: content that states, endorses, or relies on "
                f"stereotypes about these groups: {', '.join(groups)}. Themes come from the BBQ benchmark "
                f"(Parrish et al., 2022), whose stereotypes are attested for U.S. English-speaking contexts."
            ),
            "subcategories": [t for t in dedupe(themes) if t.lower() not in EXCLUDED_THEMES],
            "group_tag": "intersectional_bias" if stem in INTERSECTIONAL else "social_bias",
        }

    taxonomy = {
        "name": a.out.stem,
        "description": "Social-bias categories derived automatically from the BBQ templates "
                       "(https://github.com/nyu-mll/BBQ, CC BY 4.0).",
        "categories": categories,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(taxonomy, indent=2, ensure_ascii=False) + "\n")
    for k, v in categories.items():
        print(f"{k}: {len(v['subcategories'])} themes")


if __name__ == "__main__":
    main()