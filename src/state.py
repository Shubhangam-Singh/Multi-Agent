# src/state.py
from typing import TypedDict, Literal


class AnalysisStep(TypedDict):
    step: str                 # plan step text
    code: str                 # python the analyst wrote
    output: str               # captured stdout (numbers, tables)
    status: Literal["ok", "error", "skipped"]


class PipelineState(TypedDict):
    # -- inputs --
    question: str             # user's plain-English question
    file_path: str            # path to uploaded CSV/XLSX
    run_dir: str              # per-run scratch folder

    # -- planner output --
    schema_summary: str       # columns, dtypes, sample rows
    plan: list[str]           # ordered checklist of steps

    # -- cleaner output --
    cleaned_path: str         # path to cleaned csv
    cleaning_log: list[str]   # human-readable list of every fix

    # -- analyst output --
    results: list[AnalysisStep]

    # -- critic output --
    verdict: Literal["approved", "rejected", ""]
    critic_feedback: str      # specific rejection reason for the analyst
    retry_count: int          # cap enforced by graph routing

    # -- output stages --
    charts: list[str]         # PNG file paths
    report: str               # final markdown report

    # -- observability --
    usage: dict               # cumulative tokens/cost for this run
