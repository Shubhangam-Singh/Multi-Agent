# InsightCrew — Build Notes

Log of every non-obvious failure hit during the build and how it was fixed. One line each.

- Phase 0: `pip install --upgrade pip` fails directly on Windows venv ("please run `python.exe -m pip install --upgrade pip`" instead) — use `python -m pip install --upgrade pip`, not the bare `pip install --upgrade pip`.
