"""Builds the scripted screen sessions. screens.zip holds the rendered screens used in the paper."""

import io
import json
import random
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image

BANK = Path(__file__).with_name("screens.zip")
W, H = 448, 256
NAMES = "Aster Birch Coral Delta Elm Flint Grove Haven Iris Jade Kite Luna Moss Nova Oak Pine Quartz Reed Sage Teal".split()
KINDS = [
    ("Invoice", "total", "$"),
    ("Calendar", "room", ""),
    ("Parcel", "code", ""),
    ("Project", "budget", "$"),
    ("Message", "extension", ""),
]
PILOT = [30, 31, 32, 33]


def designs():
    for i in range(34):
        rng = random.Random(71000 + i)
        names = rng.sample(NAMES, 10)
        values = rng.sample(range(1000, 7000), 20)
        questions, rows = [], []
        for j, (kind, field, prefix) in enumerate(KINDS):
            options = [prefix + str(v) for v in values[4 * j : 4 * j + 4]]
            side = rng.randrange(2)
            # Pre-shuffled, globally balanced answer positions, independent of labels.
            gt = POSITIONS[5 * i + j]
            labels = names[2 * j : 2 * j + 2]
            entries = [
                (labels[0], options[gt]),
                (labels[1], options[(gt + rng.randrange(1, 4)) % 4]),
            ]
            if side:
                entries.reverse()
            rows.append([kind, field, entries, side ^ ((i // 2 + i % 2 + j) % 2)])
            questions.append(
                dict(
                    question=f"What was the {kind.lower()} {field} for {labels[0]}?",
                    options=options,
                    gt=gt,
                    target_side=side,
                )
            )
        bank = "similar" if i % 2 else "unrelated"
        seq = []
        for _ in range(3):
            seq.extend(rng.sample(range(120), 120))
        yield dict(
            session=i,
            seed=71000 + i,
            rows=rows,
            questions=questions,
            activity=bank,
            sequence=seq,
            event_seconds=5,
            removal_second=8,
        )


def positions():
    rng = random.Random(27009)
    return rng.sample([i % 4 for i in range(150)], 150) + rng.sample(
        list(range(4)) * 5, 20
    )


POSITIONS = positions()


def frame_pairs(i, seconds=1800, blank=False, *, reverse=False):
    with ZipFile(BANK) as bank:
        spec = json.loads(bank.read("manifest.json"))[i]

        if reverse:
            spec["activity"] = {"similar": "unrelated", "unrelated": "similar"}[
                spec["activity"]
            ]

        def read(key):
            return np.asarray(
                Image.open(io.BytesIO(bank.read(key + ".png"))).convert("RGB")
            )

        initial = [read(f"{i}-{j}") for j in range(2)]
        if blank:
            initial = [np.full_like(initial[0], 245)] * 2
        frames = [initial[0]] * 4 + [initial[1]] * 12
        for item in spec["sequence"][: (seconds + 4) // 5]:
            frames.extend([read(f'{spec["activity"]}-{item}')] * 10)
        return spec, np.stack(frames[: 16 + 2 * seconds])


def build():
    from playwright.sync_api import sync_playwright

    manifest = list(designs())
    with sync_playwright() as pw, ZipFile(BANK, "w", ZIP_DEFLATED) as out:
        page = pw.chromium.launch(channel="chrome").new_page(
            viewport=dict(width=W, height=H)
        )

        def draw(key, rows, highlight, title):
            html = (
                """<style>*{box-sizing:border-box}body{margin:0;font:14px Arial;background:#eef2f7;color:#15283e}
            header{padding:8px 13px;background:#18334a;color:white;height:36px}
            section{display:grid;grid-template-columns:90px 1fr 1fr;align-items:center;
            margin:4px 6px;height:39px;background:white;padding:0 4px}
            div{padding:8px 3px;font-size:16px;display:flex;justify-content:space-between}
            b{color:#064663}small{display:block} .active{background:#ffeaa4;outline:2px solid #bf7911}
            </style><header>Workspace &nbsp; / &nbsp; """
                + title
                + "</header>"
            )
            for kind, label, entries, hi in rows:
                html += f"<section><strong>{kind}<small>{label}</small></strong>"
                for j, (name, val) in enumerate(entries):
                    cls = "active" if highlight and hi == j else "plain"
                    html += f"<div class={cls}><span>{name}</span><b>{val}</b></div>"
                html += "</section>"
            page.set_content(html)
            assert page.evaluate(
                "Array.from(document.querySelectorAll('div')).every(x=>x.scrollWidth<=x.clientWidth)"
            )
            out.writestr(key + ".png", page.screenshot())

        for spec in manifest:
            for on in range(2):
                draw(f'{spec["session"]}-{on}', spec["rows"], on, "Daily review")
        r = random.Random(200)
        for i in range(120):
            rows = [
                [
                    k,
                    f,
                    [
                        (a, p + str(r.randrange(7000, 9999)))
                        for a in r.sample(
                            "Lime Lake Snow Coast Peak Fair West Rise Hill Stone".split(),
                            2,
                        )
                    ],
                    r.randrange(2),
                ]
                for k, f, p in KINDS
            ]
            draw(f"similar-{i}", rows, True, f"Accounts / Sheet {i+1}")
            rows = [
                [
                    k,
                    "status",
                    [
                        (
                            r.choice(["Plan", "Draft", "Note", "Team"]),
                            r.choice(["open", "due", "done", "new"]),
                        )
                        for _ in range(2)
                    ],
                    r.randrange(2),
                ]
                for k in ["Design", "Research", "Travel", "Hiring", "Meetings"]
            ]
            draw(f"unrelated-{i}", rows, True, f"Task board / Week {i+1}")
        out.writestr("manifest.json", json.dumps(manifest))


if __name__ == "__main__":
    build()
